# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from threading import Lock, get_ident
from time import perf_counter
from traceback import clear_frames
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import CompilationMode, CUDAGraphMode, set_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    model_parallel_is_initialized,
)
from vllm.ir import enable_torch_wrap
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.utils.extensible_tensor import granule_size
from vllm.utils.math_utils import round_up
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.torch_utils import set_random_seed, set_torch_threads_for_runtime
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.kv_cache import (
    commit_vmm_growth,
    get_slot_cache_budgets,
    plan_extensible_cache,
    plan_slot_kv_cache,
    prepare_slot_cache_layout,
    split_slot_cache_budget,
    validate_shared_mamba_ssu,
)
from vllm.v1.coop.memory import DeviceMemory, GlobalMemoryLedger
from vllm.v1.coop.slot import WorkerModelSlot
from vllm.v1.coop.telemetry import AsyncStepTimer, SpatialStats, StepTelemetry
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.utils import (
    _block_copy_runs,
    _copy_runs_kernel,
    clear_layer_kv_caches,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    init_workspace_manager,
    is_workspace_lane_locked,
    is_workspace_manager_initialized,
    reset_workspace_manager,
    use_workspace_lane,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

logger = init_logger(__name__)


def configure_rocm_hw_queues(num_slots: int) -> None:
    """Raise ROCm GPU_MAX_HW_QUEUES before HIP context init to avoid aliasing.

    Each GPUModelRunner creates 3 auxiliary streams in addition to its slot's
    compute_stream (4 streams/slot). Under ROCm's default GPU_MAX_HW_QUEUES=4,
    slot 1's compute_stream collides modulo-4 onto the exact same hardware AQL
    queue as slot 0's compute_stream, serializing concurrent HIP Graphs.
    """
    if not current_platform.is_rocm() or num_slots <= 1:
        return
    min_queues = max(8, 4 * num_slots + 2)
    existing = os.environ.get("GPU_MAX_HW_QUEUES")
    if existing is None:
        os.environ["GPU_MAX_HW_QUEUES"] = str(min_queues)
        logger.info(
            "Coop set GPU_MAX_HW_QUEUES=%d for %d co-resident slots on ROCm",
            min_queues,
            num_slots,
        )
_runtime_lock = Lock()


@contextmanager
def use_slot_context(spec: SlotSpec, lane_id: int) -> Iterator[None]:
    """Activate the slot configuration and workspace lane."""
    with set_current_vllm_config(spec.vllm_config), use_workspace_lane(lane_id):
        yield


class CoopMultiModelWorker:
    """Initialize the slots in one GPU runtime owned by the creating thread.

    Sets `assigned_physical_gpu_ids` process-wide when configured; vLLM's
    platform layer does not allow switching to a different physical GPU later
    in the same process.
    """

    def __init__(self, config: CoopConfig) -> None:
        if envs.VLLM_ENABLE_STARTUP_PLAN:
            raise ValueError("Coop requires VLLM_ENABLE_STARTUP_PLAN=0")
        if not _runtime_lock.acquire(blocking=False):
            raise RuntimeError("A Coop worker already owns the GPU runtime")

        self._owner_thread = get_ident()
        self._cleanup = ExitStack()
        self._cleanup.callback(_runtime_lock.release)
        self.slots: dict[str, WorkerModelSlot] = {}
        self.ledger: GlobalMemoryLedger | None = None
        self.graph_pool_mode = config.graph_pool_mode
        self.spatial_stats = SpatialStats(
            configured_mode=config.spatial_mode,
            graph_pool_mode=config.graph_pool_mode,
        )
        self._cache_layouts: dict[
            str, tuple[dict[str, KVCacheLayerConfig], list[KVCacheGroup]]
        ] = {}
        self._offloaded_weights: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._cleanup.callback(self._offloaded_weights.clear)
        try:
            if (
                torch.distributed.is_initialized()
                or model_parallel_is_initialized()
                or is_workspace_manager_initialized()
            ):
                raise RuntimeError("Coop requires an uninitialized process runtime")
            self._init_runtime(config)
            self._compute_stream = torch.accelerator.current_stream(self.device)
            self.step_timer = AsyncStepTimer(self.device)
            self._cleanup.callback(self.step_timer.clear)
            self._load_slots(config)
            self._initialize_kv_caches(config)
        except BaseException as error:
            # A loader can fail before assigning its model to the runner.
            clear_frames(error.__traceback__)
            try:
                self._cleanup.close()
            except Exception:
                logger.exception("Failed to clean up Coop worker initialization")
            raise

    def _init_runtime(self, config: CoopConfig) -> None:
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

        if not current_platform.is_cuda_alike():
            raise RuntimeError("Coop requires a CUDA or ROCm platform")
        if config.spatial_mode != "off" and len(config.slots) > 1:
            configure_rocm_hw_queues(len(config.slots))

        first = config.slots[0].vllm_config
        assigned = first.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            visible = [
                current_platform.visible_device_id_to_physical_device_id(index)
                for index in range(torch.accelerator.device_count())
            ]
            if assigned[0] not in visible:
                raise ValueError(f"Assigned physical GPU {assigned[0]} is not visible")
            set_assigned_physical_gpu_ids(assigned)
        device_index = current_platform.logical_device_id_to_visible_device_id(0)
        self.device = torch.device("cuda", device_index)
        self._cleanup.enter_context(torch.accelerator.device_index(device_index))
        for spec in config.slots:
            current_platform.check_if_supports_dtype(
                spec.vllm_config.model_config.dtype
            )

        self._cleanup.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        torch.set_float32_matmul_precision(envs.VLLM_FLOAT32_MATMUL_PRECISION)

        if any(
            spec.vllm_config.compilation_config.mode != CompilationMode.NONE
            for spec in config.slots
        ):
            dynamo_cfg = torch._dynamo.config
            prev_cache_limit = dynamo_cfg.cache_size_limit
            prev_accum_limit = dynamo_cfg.accumulated_cache_size_limit
            min_limit = 64 * len(config.slots)

            def _restore_dynamo_limits() -> None:
                dynamo_cfg.cache_size_limit = prev_cache_limit
                dynamo_cfg.accumulated_cache_size_limit = prev_accum_limit

            self._cleanup.callback(_restore_dynamo_limits)
            dynamo_cfg.cache_size_limit = max(prev_cache_limit, min_limit)
            dynamo_cfg.accumulated_cache_size_limit = max(prev_accum_limit, min_limit)

        self._cleanup.enter_context(first.kernel_config.ir_op_priority.set_priority())
        self._cleanup.enter_context(
            enable_torch_wrap(first.compilation_config.ir_enable_torch_wrap)
        )

        # Register cleanup before creating groups so a partial init is covered.
        self._cleanup.callback(cleanup_dist_env_and_memory)
        with set_current_vllm_config(first):
            init_worker_distributed_environment(
                first,
                rank=0,
                distributed_init_method=get_file_store_init_method(),
                local_rank=0,
                backend=current_platform.dist_backend,
            )
        init_workspace_manager(self.device, num_ubatches=1, num_lanes=len(config.slots))
        self._cleanup.callback(reset_workspace_manager)

    def _slot_stream(self, slot: WorkerModelSlot) -> torch.Stream:
        return slot.compute_stream or self._compute_stream

    def _load_slots(self, config: CoopConfig) -> None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        use_per_slot_streams = config.spatial_mode != "off" and len(config.slots) > 1
        self._cleanup.callback(self.slots.clear)
        # Pre-allocate and bind all slot compute streams contiguously BEFORE any
        # GPUModelRunner creates auxiliary streams (output_copy_stream, etc.) so
        # compute streams land on distinct ROCm hardware AQL queues even if
        # GPU_MAX_HW_QUEUES was already fixed to 4 before Coop startup.
        if use_per_slot_streams:
            slot_streams = [
                torch.Stream(device=self.device, priority=spec.stream_priority)
                for spec in config.slots
            ]
            if current_platform.is_rocm():
                bind_buf = torch.empty(1, dtype=torch.uint8, device=self.device)
                for stream in slot_streams:
                    with stream:
                        bind_buf.zero_()
                        bind_buf.record_stream(stream)
                for stream in slot_streams:
                    stream.synchronize()
                del bind_buf
        else:
            slot_streams = [self._compute_stream for _ in config.slots]

        for lane_id, (spec, stream) in enumerate(zip(config.slots, slot_streams)):
            compilation = spec.vllm_config.compilation_config
            uses_graphs = (
                compilation.cudagraph_mode != CUDAGraphMode.NONE
                or compilation.cudagraph_mm_encoder
            )
            graph_pool = (
                current_platform.graph_pool_handle()
                if config.graph_pool_mode == "per_slot" and uses_graphs
                else None
            )
            record_graph_metrics = (
                config.enable_step_telemetry
                or config.scheduling_policy == "gpu_time_drr"
            )
            with use_slot_context(spec, lane_id), stream:
                set_random_seed(spec.vllm_config.model_config.seed)
                runner = GPUModelRunner(spec.vllm_config, self.device)
                if (
                    record_graph_metrics
                    and compilation.cudagraph_mode != CUDAGraphMode.NONE
                ):
                    runner.observability_config = replace(
                        runner.observability_config, cudagraph_metrics=True
                    )
                slot = WorkerModelSlot(
                    spec,
                    lane_id,
                    runner,
                    compute_stream=stream,
                    graph_pool=graph_pool,
                )
                self._cleanup.callback(_shutdown_slot, slot)
                logger.info(
                    "Loading Coop slot %r on workspace lane %d "
                    "(stream_priority=%d, graph_pool_mode=%s)",
                    spec.model_id,
                    lane_id,
                    spec.stream_priority,
                    config.graph_pool_mode,
                )
                runner.load_model()
                self.slots[spec.model_id] = slot
        # Match native GPUWorker: drop Torch intra-op threads to 1 after loading
        # weights to avoid 32-thread OpenMP spinning on every small CPU op.
        set_torch_threads_for_runtime()

    def _initialize_kv_caches(self, config: CoopConfig) -> None:
        elastic = config.elastic_mode != "static"
        use_vmm = elastic and config.elastic_backend != "rebuild"
        if use_vmm and (reason := vmm_unavailable_reason()) is not None:
            if config.elastic_backend == "vmm":
                raise ValueError(f"Coop VMM cache unavailable: {reason}")
            logger.info("Coop using rebuild cache backend: %s", reason)
            use_vmm = False

        layouts = {}
        slot_peaks: list[int] = []
        graph_reserve = 0
        for model_id, slot in self.slots.items():
            runner = slot.model_runner
            with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
                layouts[model_id] = prepare_slot_cache_layout(
                    slot.spec, runner, prefer_block_compact=False
                )
                torch.accelerator.reset_peak_memory_stats(self.device)
                runner.profile_run()
                _, _, stats = self._log_memory(f"profile {model_id!r}")
                if (
                    elastic
                    and not use_vmm
                    and slot.spec.vllm_config.compilation_config.cudagraph_mode
                    != CUDAGraphMode.NONE
                ):
                    graph_reserve += runner.profile_cudagraph_memory()
            # Track allocated activation delta; safety_margin_bytes absorbs
            # caching-allocator reservation growth checked after KV init/warmup.
            slot_peaks.append(
                stats["allocated_bytes.all.peak"] - stats["allocated_bytes.all.current"]
            )
        # Spatial co-execution can overlap up to K slots' transient peaks.
        if config.spatial_mode != "off" and len(slot_peaks) >= 2:
            max_k = min(len(slot_peaks), config.max_concurrent_slots or 2)
            transient_peak = sum(sorted(slot_peaks, reverse=True)[:max_k])
        else:
            transient_peak = max(slot_peaks, default=0)

        validate_shared_mamba_ssu(
            (slot.spec, layouts[model_id][0].values())
            for model_id, slot in self.slots.items()
        )
        torch.accelerator.empty_cache()
        free, total, stats = self._log_memory("before KV allocation")
        limit = min(config.device_soft_limit_bytes, total)
        sample = DeviceMemory(
            free,
            total,
            stats["allocated_bytes.all.current"],
            stats["reserved_bytes.all.current"],
        )
        initial_blocks: dict[str, int] = {}
        slot_vmm_granules: dict[str, int] = {}
        if elastic:
            self.ledger = GlobalMemoryLedger(
                sample,
                device_soft_limit_bytes=config.device_soft_limit_bytes,
                non_cache_resident_bytes=sample.used_bytes + graph_reserve,
                transient_peak_bytes=transient_peak,
                safety_margin_bytes=config.safety_margin_bytes,
            )
            budgets = split_slot_cache_budget(config, self.ledger.cache_budget)
            if use_vmm:
                try:
                    base_granule = granule_size(
                        torch.accelerator.current_device_index()
                    )
                    desired_granule = (
                        round_up(
                            max(base_granule, config.vmm_chunk_bytes), base_granule
                        )
                        if config.vmm_chunk_bytes is not None
                        else base_granule
                    )
                    for model_id, slot in self.slots.items():
                        with use_slot_context(slot.spec, slot.lane_id):
                            planned = False
                            last_error: ValueError | None = None
                            candidates = (
                                [desired_granule, base_granule]
                                if desired_granule != base_granule
                                else [base_granule]
                            )
                            for cand_granule in candidates:
                                try:
                                    (
                                        slot.kv_cache_config,
                                        slot.scheduler_kv_cache_config,
                                        initial_blocks[model_id],
                                        slot.memory.min_committed_blocks,
                                    ) = plan_extensible_cache(
                                        slot.spec,
                                        *layouts[model_id],
                                        capacity_bytes=self.ledger.cache_budget,
                                        initial_bytes=budgets[model_id],
                                        device=self.device,
                                        granule=cand_granule,
                                        initial_kv_mode=config.initial_kv_mode,
                                    )
                                    slot_vmm_granules[model_id] = cand_granule
                                    planned = True
                                    break
                                except ValueError as err:
                                    last_error = err
                            if not planned:
                                cur_layout = (
                                    slot.spec.vllm_config.cache_config
                                    .get_resolved_kv_cache_layout()
                                )
                                if (
                                    cur_layout.is_block_compact
                                    or envs.VLLM_KV_CACHE_LAYOUT is not None
                                ):
                                    assert last_error is not None
                                    raise last_error
                                logger.info(
                                    "Coop slot %r falling back from %s to "
                                    "block-compact VMM layout: %s",
                                    model_id,
                                    cur_layout.name,
                                    last_error,
                                )
                                # Reset resolved layout so prepare_slot_cache_layout
                                # actually re-resolves to a block-compact layout.
                                slot.spec.vllm_config.cache_config.kv_cache_layout = (
                                    None
                                )
                                layouts[model_id] = prepare_slot_cache_layout(
                                    slot.spec,
                                    slot.model_runner,
                                    prefer_block_compact=True,
                                )
                                (
                                    slot.kv_cache_config,
                                    slot.scheduler_kv_cache_config,
                                    initial_blocks[model_id],
                                    slot.memory.min_committed_blocks,
                                ) = plan_extensible_cache(
                                    slot.spec,
                                    *layouts[model_id],
                                    capacity_bytes=self.ledger.cache_budget,
                                    initial_bytes=budgets[model_id],
                                    device=self.device,
                                    granule=base_granule,
                                    initial_kv_mode=config.initial_kv_mode,
                                )
                                slot_vmm_granules[model_id] = base_granule
                except ValueError as error:
                    if config.elastic_backend == "vmm":
                        raise ValueError(
                            f"Coop VMM cache unavailable: {error}"
                        ) from error
                    logger.info("Coop using rebuild cache backend: %s", error)
                    initial_blocks.clear()
                    slot_vmm_granules.clear()
        else:
            budgets = get_slot_cache_budgets(
                config,
                free_bytes=free,
                total_bytes=total,
                transient_peak_bytes=transient_peak,
            )
            self.ledger = GlobalMemoryLedger(
                sample,
                device_soft_limit_bytes=config.device_soft_limit_bytes,
                non_cache_resident_bytes=sample.used_bytes,
                transient_peak_bytes=transient_peak,
                safety_margin_bytes=config.safety_margin_bytes,
            )

        # Check each model's minimum capacity before allocating any of the caches.
        vmm_active = bool(initial_blocks)
        for model_id, slot in self.slots.items():
            if vmm_active:
                slot.memory.backend = "vmm"
                continue
            if elastic:
                slot.memory.backend = "rebuild"
            with use_slot_context(slot.spec, slot.lane_id):
                slot.kv_cache_config, slot.scheduler_kv_cache_config = (
                    plan_slot_kv_cache(slot.spec, *layouts[model_id], budgets[model_id])
                )

        torch.accelerator.reset_peak_memory_stats(self.device)
        for model_id, slot in self.slots.items():
            with use_slot_context(slot.spec, slot.lane_id):
                # Under VMM, commit up to min_committed_blocks + 2 (bounded by
                # initial_blocks so it never exceeds budgets[model_id]) so V2
                # mixed prefill+decode warmup has > required blocks before
                # single-pass Graph capture; expand to final working-set/budget
                # right after Graph capture.
                pre_capture_blocks = (
                    min(
                        initial_blocks[model_id],
                        slot.memory.min_committed_blocks + 2,
                    )
                    if vmm_active
                    else None
                )
                self._allocate_slot_cache(
                    slot,
                    budgets[model_id],
                    committed_blocks=pre_capture_blocks,
                    vmm_chunk_bytes=slot_vmm_granules.get(model_id),
                )
            if not vmm_active and self.ledger is not None:
                self.ledger.reserve_slot(model_id, slot.memory.physical_cache_bytes)
                slot.memory.initial_cache_bytes = slot.memory.physical_cache_bytes
        if elastic:
            self._cache_layouts = layouts
        self._check_memory_limit("after KV allocation", limit)

        for model_id, slot in self.slots.items():
            with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
                torch.accelerator.reset_peak_memory_stats(self.device)
                _warmup_slot(slot)
                self._check_memory_limit(f"warmup {model_id!r}", limit)

        graph_slots = [
            slot
            for slot in self.slots.values()
            if (
                slot.spec.vllm_config.compilation_config.cudagraph_mode
                != CUDAGraphMode.NONE
                or slot.spec.vllm_config.compilation_config.cudagraph_mm_encoder
            )
        ]
        if graph_slots:
            self._cleanup.callback(self._release_slot_graphs, graph_slots)
        for slot in graph_slots:
            self._capture_slot_graphs(slot, limit)

        if vmm_active:
            torch.accelerator.empty_cache()
            post_free, post_total, post_stats = self._log_memory(
                "after Graph capture (pre-VMM commit)"
            )
            post_sample = DeviceMemory(
                post_free,
                post_total,
                post_stats["allocated_bytes.all.current"],
                post_stats["reserved_bytes.all.current"],
            )
            pre_vmm_bytes = sum(
                s.memory.physical_cache_bytes for s in self.slots.values()
            )
            self.ledger = GlobalMemoryLedger(
                post_sample,
                device_soft_limit_bytes=config.device_soft_limit_bytes,
                non_cache_resident_bytes=max(0, post_sample.used_bytes - pre_vmm_bytes),
                transient_peak_bytes=transient_peak,
                safety_margin_bytes=config.safety_margin_bytes,
            )
            if pre_vmm_bytes > self.ledger.cache_budget:
                raise ValueError(
                    f"Coop post-capture VMM KV budget ({self.ledger.cache_budget} "
                    f"bytes) is smaller than pre-committed minimum "
                    f"({pre_vmm_bytes} bytes) after Graph capture; increase "
                    f"device_soft_limit_bytes ({config.device_soft_limit_bytes})"
                )
            # Reserve every slot's already-committed pre-capture bytes first so
            # asymmetric slot minimums never collide with a peer's growth.
            for model_id, slot in self.slots.items():
                self.ledger.reserve_slot(model_id, slot.memory.physical_cache_bytes)
            final_budgets = split_slot_cache_budget(config, self.ledger.cache_budget)
            for model_id, slot in self.slots.items():
                cache = slot.model_runner.extensible_kv_cache
                assert cache is not None
                prev_bytes = slot.memory.physical_cache_bytes
                slot_cap_bytes = min(
                    final_budgets[model_id],
                    prev_bytes + self.ledger.available_cache_bytes,
                )
                max_blocks = cache.blocks_within(slot_cap_bytes)
                target_blocks = (
                    min(max_blocks, initial_blocks[model_id])
                    if config.initial_kv_mode == "working_set"
                    else max_blocks
                )
                target_blocks = max(target_blocks, cache.num_committed_blocks)
                # Unlock full logical capacity of the rounded physical VMM chunk(s).
                target_blocks = min(
                    max_blocks,
                    max(
                        target_blocks,
                        cache.blocks_within(cache.physical_bytes_for(target_blocks)),
                    ),
                )
                target_blocks = max(target_blocks, cache.num_committed_blocks)
                if target_blocks > cache.num_committed_blocks:
                    with use_slot_context(slot.spec, slot.lane_id):
                        commit_vmm_growth(cache, target_blocks)
                        cache.warmup_committable_blocks = target_blocks
                        slot.memory.physical_cache_bytes = cache.physical_bytes
                delta_bytes = slot.memory.physical_cache_bytes - prev_bytes
                if delta_bytes > 0:
                    self.ledger.grant_slot(model_id, delta_bytes)
                slot.memory.initial_cache_bytes = slot.memory.physical_cache_bytes
                logger.info(
                    "Coop slot %r VMM final commit (%s, chunk=%d MiB): "
                    "committed=%d/%d blocks (%.2f GiB physical, budget=%.2f GiB)",
                    model_id,
                    config.initial_kv_mode,
                    cache.buffer.granularity >> 20,
                    cache.num_committed_blocks,
                    cache.capacity_blocks,
                    slot.memory.physical_cache_bytes / (1 << 30),
                    final_budgets[model_id] / (1 << 30),
                )
            self._check_memory_limit("after final VMM commit", limit)

        self._configure_spatial(config)

    def _configure_spatial(self, config: CoopConfig) -> None:
        if config.spatial_mode == "off" or len(self.slots) < 2:
            self.spatial_stats = SpatialStats(
                configured_mode=config.spatial_mode,
                enabled=False,
                graph_pool_mode=config.graph_pool_mode,
            )
            return
        if config.spatial_mode in ("complementary", "concurrent"):
            self.spatial_stats = SpatialStats(
                configured_mode=config.spatial_mode,
                enabled=True,
                graph_pool_mode=config.graph_pool_mode,
            )
            return
        serial_ms, concurrent_ms = self._probe_spatial_coexecution()
        speedup = serial_ms / concurrent_ms if concurrent_ms > 0 else 0.0
        enabled = speedup >= config.spatial_min_speedup_ratio
        self.spatial_stats = SpatialStats(
            configured_mode="auto",
            enabled=enabled,
            graph_pool_mode=config.graph_pool_mode,
            probe_serial_ms=serial_ms,
            probe_concurrent_ms=concurrent_ms,
            probe_speedup=speedup,
        )
        logger.info(
            "Coop spatial probe: serial=%.3fms, concurrent=%.3fms, "
            "speedup=%.3fx -> enabled=%s",
            serial_ms,
            concurrent_ms,
            speedup,
            enabled,
        )

    def _probe_spatial_coexecution(self) -> tuple[float, float]:
        slot_a, slot_b = tuple(self.slots.values())[:2]

        def probe_direction(
            prefill_slot: WorkerModelSlot, decode_slot: WorkerModelSlot
        ) -> tuple[float, float]:
            stream_p = self._slot_stream(prefill_slot)
            stream_d = self._slot_stream(decode_slot)
            prefill_tokens = min(256, prefill_slot.model_runner.max_num_tokens)
            decode_tokens = 1
            # On a shared global Graph pool, refuse concurrent probing whenever
            # prefill_slot may replay a Graph (Piecewise/Full mode or 1-token-
            # per-req Decode Graph when prefill_tokens <= max_num_reqs).
            if (
                self.graph_pool_mode == "shared"
                and prefill_slot.graph_captured
                and decode_slot.graph_captured
                and (
                    prefill_slot.has_piecewise_graphs
                    or prefill_tokens <= prefill_slot.model_runner.max_num_reqs
                )
            ):
                return 1.0, 1.0

            def run_pair(*, concurrent: bool) -> float:
                start = torch.Event(device=self.device, enable_timing=True)
                end_p = torch.Event(device=self.device, enable_timing=True)
                end_d = torch.Event(device=self.device, enable_timing=True)
                torch.accelerator.synchronize(self.device)
                with (
                    use_slot_context(prefill_slot.spec, prefill_slot.lane_id),
                    stream_p,
                ):
                    start.record(stream_p)
                    prefill_slot.model_runner._dummy_run(prefill_tokens, skip_eplb=True)
                    end_p.record(stream_p)
                with (
                    use_slot_context(decode_slot.spec, decode_slot.lane_id),
                    stream_d,
                ):
                    if concurrent:
                        stream_d.wait_event(start)
                    else:
                        stream_d.wait_stream(stream_p)
                    decode_slot.model_runner._dummy_run(decode_tokens, skip_eplb=True)
                    end_d.record(stream_d)
                end_p.synchronize()
                end_d.synchronize()
                return max(start.elapsed_time(end_p), start.elapsed_time(end_d))

            run_pair(concurrent=False)
            run_pair(concurrent=True)
            serial = sorted(run_pair(concurrent=False) for _ in range(3))[1]
            concurrent = sorted(run_pair(concurrent=True) for _ in range(3))[1]
            return serial, concurrent

        ab = probe_direction(slot_a, slot_b)
        ba = probe_direction(slot_b, slot_a)
        # Gate conservatively on the slower direction so both pairings win.
        speedup_ab = ab[0] / ab[1] if ab[1] > 0 else 0.0
        speedup_ba = ba[0] / ba[1] if ba[1] > 0 else 0.0
        return ab if speedup_ab <= speedup_ba else ba

    def _capture_slot_graphs(self, slot: WorkerModelSlot, limit: int) -> None:
        model_id = slot.spec.model_id
        runner = slot.model_runner
        manager = runner.cudagraph_manager
        assert manager is not None
        capture_encoder = (
            runner.model_state.supports_mm_inputs
            and runner.model_state.encoder_runner.has_cudagraph()
        )
        if not manager.needs_capture() and not capture_encoder:
            raise ValueError(f"Coop slot {model_id!r} has no CUDA Graphs to capture")

        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            if slot.graph_pool is not None:
                wrappers: list[CUDAGraphWrapper | BreakableCUDAGraphWrapper] = [
                    *CUDAGraphWrapper._all_instances,
                    *BreakableCUDAGraphWrapper._all_instances,
                ]
                for wrapper in wrappers:
                    if wrapper.vllm_config is slot.spec.vllm_config:
                        wrapper.graph_pool = slot.graph_pool
            torch.accelerator.reset_peak_memory_stats(self.device)
            start = perf_counter()
            slot.graph_capture_bytes = runner.capture_model(lock_current_lane_only=True)
            slot.graph_capture_seconds = perf_counter() - start
            has_piecewise = (
                manager.cudagraph_mode.has_piecewise_cudagraphs()
                or manager.cudagraph_mode == CUDAGraphMode.FULL
            )
            slot.has_piecewise_graphs = has_piecewise
            slot.graph_captured = bool(manager.graphs) or has_piecewise
            decode_reqs = [
                desc.num_reqs if desc.num_reqs is not None else desc.num_tokens
                for desc in manager.graphs
                if desc.num_active_loras == 0 and desc.uniform_token_count in (None, 1)
            ]
            slot.captured_decode_max_reqs = min(
                runner.max_num_reqs, max(decode_reqs, default=0)
            )
            assert is_workspace_lane_locked(slot.lane_id)
            assert all(
                sibling.graph_captured
                or sibling.spec.vllm_config.compilation_config.cudagraph_mm_encoder
                or not is_workspace_lane_locked(sibling.lane_id)
                for sibling in self.slots.values()
            )
            self._check_memory_limit(f"capture {model_id!r}", limit)

    def _release_slot_graphs(self, slots: list[WorkerModelSlot]) -> None:
        # Runner shutdown resets the shared pool; release all graphs first.
        try:
            torch.accelerator.synchronize(self.device)
        except RuntimeError:
            logger.warning(
                "Coop device synchronize failed before releasing Graphs",
                exc_info=True,
            )
        for slot in slots:
            manager = slot.model_runner.cudagraph_manager
            if manager is not None:
                manager.release_graphs()

    def release_slot_cache(self, model_id: str) -> None:
        slot = self.slots[model_id]
        if slot.last_step_end_event is not None:
            slot.last_step_end_event.synchronize()
        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            slot.model_runner.reset_encoder_cache()
            if (cache := slot.model_runner.extensible_kv_cache) is not None:
                cache.commit(0, shrink=True)
                cache.warmup_committable_blocks = 0
            else:
                self._drop_rebuild_cache(slot)
            slot.memory.physical_cache_bytes = 0

    def cache_bytes_for_blocks(self, model_id: str, blocks: int) -> int:
        slot = self.slots[model_id]
        if (cache := slot.model_runner.extensible_kv_cache) is not None:
            return cache.physical_bytes_for(min(blocks, cache.capacity_blocks))
        config = slot.kv_cache_config
        assert config is not None
        (stage,) = config.pipeline_stages
        size = blocks * stage.bytes_per_block
        return round_up(size, 4096) if current_platform.is_rocm() else size

    def device_memory(self) -> DeviceMemory:
        free, total = torch.accelerator.get_memory_info(self.device)
        return DeviceMemory(
            free,
            total,
            torch.accelerator.memory_allocated(self.device),
            torch.accelerator.memory_reserved(self.device),
        )

    def grow_vmm_cache(
        self, model_id: str, budget: int, limit: int, *, min_blocks: int = 0
    ) -> int:
        slot = self.slots[model_id]
        cache = slot.model_runner.extensible_kv_cache
        assert cache is not None
        blocks = cache.blocks_within(budget)
        if blocks < min_blocks:
            raise ValueError(
                f"Coop slot {model_id!r} needs {min_blocks} committed KV blocks "
                f"but {budget} bytes can back only {blocks}"
            )
        if blocks <= cache.num_committed_blocks:
            return cache.num_committed_blocks
        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            torch.accelerator.empty_cache()
            free, total = torch.accelerator.get_memory_info(self.device)
            delta = cache.physical_bytes_for(blocks) - cache.physical_bytes
            if total - free + delta > limit:
                raise ValueError(
                    f"Coop slot {model_id!r} VMM growth exceeds device limit"
                )
            commit_vmm_growth(cache, blocks)
            cache.warmup_committable_blocks = blocks
            slot.memory.physical_cache_bytes = cache.physical_bytes
        return blocks

    def shrink_vmm_cache(self, model_id: str, target_blocks: int) -> int:
        """Non-destructively uncommit tail granules past `target_blocks`."""
        slot = self.slots[model_id]
        cache = slot.model_runner.extensible_kv_cache
        assert cache is not None
        if target_blocks >= cache.num_committed_blocks:
            return 0
        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            freed = cache.shrink_committed(target_blocks)
            cache.warmup_committable_blocks = cache.num_committed_blocks
            slot.memory.physical_cache_bytes = cache.physical_bytes
        return freed

    def compact_vmm_blocks(
        self,
        model_id: str,
        src_ids: Sequence[int],
        dst_ids: Sequence[int],
        req_block_updates: Mapping[str, tuple[list[int], ...]],
    ) -> None:
        """Relocate live tail KV blocks into low-index free blocks on GPU."""
        if not src_ids:
            return
        slot = self.slots[model_id]
        runner = slot.model_runner
        cache = runner.extensible_kv_cache
        assert cache is not None
        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            committed = cache.num_committed_blocks
            block_views = [
                cache.buffer.segment_view(seg_idx)[: committed * stride].view(
                    committed, stride
                )
                for seg_idx, stride in enumerate(cache.segment_strides)
            ]
            if self.device.type == "cuda" and block_views:
                # Copy directly via native zero-temp-buffer Triton block-copy
                # kernel (src_ids and dst_ids are strictly disjoint).
                from vllm.triton_utils import tl, triton

                block_ids = np.asarray([src_ids, dst_ids], dtype=np.int64)
                assert not np.intersect1d(*block_ids).size
                runs = np.concatenate(
                    [_block_copy_runs(blocks, block_ids) for blocks in block_views],
                    axis=1,
                )
                bits = int(np.bitwise_or.reduce(runs, axis=None))
                word_bytes = min(8, bits & -bits)
                runs[2] //= word_bytes
                block = 4096
                grid = (runs.shape[1], triton.cdiv(int(runs[2].max()), block))
                _copy_runs_kernel[grid](
                    torch.from_numpy(runs).to(self.device, non_blocking=True),
                    runs.shape[1],
                    WORD={8: tl.int64, 4: tl.int32, 2: tl.int16, 1: tl.int8}[
                        word_bytes
                    ],
                    BLOCK=block,
                )
            else:
                for blocks_view in block_views:
                    for src_id, dst_id in zip(src_ids, dst_ids):
                        blocks_view[dst_id].copy_(blocks_view[src_id])
            for req_id, updated_ids in req_block_updates.items():
                req_index = runner.req_states.req_id_to_index.get(req_id)
                if req_index is not None:
                    runner.block_tables.append_block_ids(
                        req_index, updated_ids, overwrite=True
                    )
            if req_block_updates:
                runner.block_tables.apply_staged_writes()

    def offload_slot_weights(self, model_id: str) -> int:
        """Offload a reclaimed slot's exclusive GPU weights/buffers to host RAM."""
        if model_id in self._offloaded_weights:
            raise ValueError(f"Coop slot {model_id!r} weights are already offloaded")
        slot = self.slots[model_id]
        runner = slot.model_runner
        stream = self._slot_stream(slot)
        if slot.last_step_end_event is not None:
            slot.last_step_end_event.synchronize()
        stream.synchronize()

        # Never offload storages shared with peer slots (e.g. cached RoPE buffers).
        peer_ptrs: set[int] = set()
        for other_id, other_slot in self.slots.items():
            if other_id == model_id:
                continue
            other_model = other_slot.model_runner.model
            for t in (*other_model.parameters(), *other_model.buffers()):
                if t.device.type == self.device.type and t.numel() > 0:
                    peer_ptrs.add(t.untyped_storage().data_ptr())

        with use_slot_context(slot.spec, slot.lane_id), stream:
            released_graph = False
            if runner.cudagraph_manager is not None and slot.graph_captured:
                runner.cudagraph_manager.release_graphs()
                released_graph = True
            encoder_runner = getattr(runner.model_state, "encoder_runner", None)
            if encoder_runner is not None and encoder_runner.has_cudagraph():
                encoder_mgr = getattr(encoder_runner, "cudagraph_manager", None)
                if encoder_mgr is not None and hasattr(encoder_mgr, "release_graphs"):
                    encoder_mgr.release_graphs()
                    released_graph = True
            if released_graph:
                current_workspace_manager().unlock_lane(slot.lane_id)
                slot.graph_captured = False
                slot.has_piecewise_graphs = False
                slot.captured_decode_max_reqs = 0
                slot.graph_capture_bytes = 0
                slot.graph_capture_seconds = 0.0
                slot.memory.needs_graph_recapture = True

            # Only offload tensors that exclusively own their full storage (not
            # shared with peer slots, not aliased within the model, and not a
            # partial slice/view) so wake_slot_weights preserves aliasing and
            # exact byte accounting.
            slot_tensors = [
                t
                for t in (*runner.model.parameters(), *runner.model.buffers())
                if t.device.type == self.device.type and t.numel() > 0
            ]
            local_ptr_counts: dict[int, int] = {}
            for tensor in slot_tensors:
                ptr = tensor.untyped_storage().data_ptr()
                local_ptr_counts[ptr] = local_ptr_counts.get(ptr, 0) + 1

            backups: list[tuple[torch.Tensor, torch.Tensor]] = []
            freed_bytes = 0
            for tensor in slot_tensors:
                storage = tensor.untyped_storage()
                ptr = storage.data_ptr()
                if (
                    ptr in peer_ptrs
                    or local_ptr_counts[ptr] > 1
                    or tensor.storage_offset() != 0
                    or tensor.nbytes != storage.nbytes()
                ):
                    continue
                freed_bytes += storage.nbytes()
                cpu_copy = tensor.data.detach().to("cpu", non_blocking=False)
                backups.append((tensor, cpu_copy))
                tensor.data = torch.empty(0, dtype=tensor.dtype, device=self.device)
            self._offloaded_weights[model_id] = backups
            slot.memory.offloaded_weight_bytes = freed_bytes
            torch.accelerator.empty_cache()
        return freed_bytes

    def wake_slot_weights(self, model_id: str, limit: int) -> int:
        """Restore a slot's offloaded weights back onto the GPU atomically."""
        backups = self._offloaded_weights.get(model_id)
        if backups is None:
            raise ValueError(f"Coop slot {model_id!r} weights are not offloaded")
        slot = self.slots[model_id]
        stream = self._slot_stream(slot)
        restored_bytes = slot.memory.offloaded_weight_bytes
        with use_slot_context(slot.spec, slot.lane_id), stream:
            restored: list[torch.Tensor] = []
            try:
                for tensor, cpu_copy in backups:
                    tensor.data = cpu_copy.to(self.device, non_blocking=False)
                    restored.append(tensor)
                self._check_memory_limit(f"wake weights {model_id!r}", limit)
            except BaseException:
                for tensor in restored:
                    tensor.data = torch.empty(0, dtype=tensor.dtype, device=self.device)
                torch.accelerator.empty_cache()
                raise
            self._offloaded_weights.pop(model_id)
            slot.memory.offloaded_weight_bytes = 0
        return restored_bytes

    def recapture_slot_graphs(self, model_id: str, limit: int) -> None:
        """Recapture CUDA/HIP Graphs for a slot after reloading offloaded weights."""
        slot = self.slots[model_id]
        compilation = slot.spec.vllm_config.compilation_config
        if (
            compilation.cudagraph_mode != CUDAGraphMode.NONE
            or compilation.cudagraph_mm_encoder
        ) and (slot.memory.needs_graph_recapture or not slot.graph_captured):
            self._capture_slot_graphs(slot, limit)
            slot.memory.needs_graph_recapture = False

    def rebuild_slot_cache(self, model_id: str, budget: int, limit: int) -> None:
        slot = self.slots[model_id]
        with use_slot_context(slot.spec, slot.lane_id), self._slot_stream(slot):
            torch.accelerator.empty_cache()
            free, total = torch.accelerator.get_memory_info(self.device)
            if total - free + budget > limit:
                raise ValueError(f"Coop slot {model_id!r} rebuild exceeds device limit")
            slot.kv_cache_config, slot.scheduler_kv_cache_config = plan_slot_kv_cache(
                slot.spec, *self._cache_layouts[model_id], budget
            )
            try:
                torch.accelerator.reset_peak_memory_stats(self.device)
                self._allocate_slot_cache(slot, budget)
                _warmup_slot(slot)
                self._check_memory_limit(f"rebuild {model_id!r}", limit)
                if (
                    slot.spec.vllm_config.compilation_config.cudagraph_mode
                    != CUDAGraphMode.NONE
                ):
                    self._capture_slot_graphs(slot, limit)
            except BaseException:
                torch.accelerator.synchronize(self.device)
                self._drop_rebuild_cache(slot)
                slot.memory.physical_cache_bytes = 0
                raise

    def _drop_rebuild_cache(self, slot: WorkerModelSlot) -> None:
        runner = slot.model_runner
        if runner.cudagraph_manager is not None:
            runner.cudagraph_manager.release_graphs()
            runner.cudagraph_manager = None
        runner.fast_prefill = None
        current_workspace_manager().unlock_lane(slot.lane_id)
        slot.graph_captured = False
        slot.has_piecewise_graphs = False
        slot.captured_decode_max_reqs = 0
        slot.graph_capture_bytes = 0
        slot.graph_capture_seconds = 0.0
        runner.kv_caches.clear()
        runner.kv_caches_by_layer.clear()
        runner.attn_groups.clear()
        runner.replayssm_block_copy_tensors.clear()
        runner.kv_block_zeroer = None
        if hasattr(runner.model_state, "_mamba_ctx"):
            runner.model_state._mamba_ctx = None
        clear_layer_kv_caches(runner.model.modules())
        torch.accelerator.empty_cache()

    def _allocate_slot_cache(
        self,
        slot: WorkerModelSlot,
        budget: int,
        *,
        committed_blocks: int | None = None,
        vmm_chunk_bytes: int | None = None,
    ) -> None:
        runner = slot.model_runner
        cache = slot.kv_cache_config
        assert cache is not None
        runner.initialize_kv_cache(
            cache,
            extensible=committed_blocks is not None,
            shrinkable=committed_blocks is not None,
            graph_pool=slot.graph_pool,
            vmm_chunk_bytes=vmm_chunk_bytes,
        )
        if cache.needs_kv_cache_zeroing:
            runner._init_kv_zero_meta()

        if committed_blocks is None:
            # Multiple layer views and tensor descriptors can share one allocation.
            storage_bytes = {}
            for tensor in runner.kv_caches:
                storage = tensor.untyped_storage()
                storage_bytes[storage.data_ptr()] = storage.nbytes()
            backing_bytes = sum(storage_bytes.values())
        else:
            extensible = runner.extensible_kv_cache
            assert extensible is not None
            extensible.commit(committed_blocks)
            extensible.warmup_committable_blocks = committed_blocks
            backing_bytes = extensible.physical_bytes
            slot.memory.reserved_cache_bytes = extensible.buffer.capacity_bytes
        model_id = slot.spec.model_id
        if backing_bytes > budget:
            raise ValueError(
                f"Coop slot {model_id!r} allocated {backing_bytes} KV cache bytes "
                f"with a budget of {budget} bytes"
            )
        slot.memory.physical_cache_bytes = backing_bytes
        logger.info(
            "Coop slot %r KV cache: layout=%s, group_block_sizes=%s, blocks=%d, "
            "backing_bytes=%d, budget_bytes=%d",
            model_id,
            cache.kv_cache_layout,
            [group.block_size for group in cache.kv_cache_groups],
            cache.num_blocks,
            backing_bytes,
            budget,
        )

    def _log_memory(self, phase: str) -> tuple[int, int, dict[str, int]]:
        free, total = torch.accelerator.get_memory_info(self.device)
        stats = torch.accelerator.memory_stats(self.device)
        logger.info(
            "Coop %s memory (bytes): device_free=%d, device_total=%d, "
            "torch_allocated=%d, torch_peak_allocated=%d, "
            "torch_reserved=%d, torch_peak_reserved=%d",
            phase,
            free,
            total,
            stats["allocated_bytes.all.current"],
            stats["allocated_bytes.all.peak"],
            stats["reserved_bytes.all.current"],
            stats["reserved_bytes.all.peak"],
        )
        return free, total, stats

    def _check_memory_limit(self, phase: str, limit: int) -> None:
        torch.accelerator.synchronize(self.device)
        free, total, stats = self._log_memory(phase)
        # The current reservation is already part of device usage.
        reserve_growth = (
            stats["reserved_bytes.all.peak"] - stats["reserved_bytes.all.current"]
        )
        used = total - free + reserve_growth
        if used > limit:
            raise ValueError(
                f"Coop {phase} device memory estimate {used} bytes exceeds "
                f"the soft limit of {limit} bytes"
            )

    def launch_slot_step(
        self,
        model_id: str,
        scheduler_output: "SchedulerOutput",
        *,
        telemetry: StepTelemetry | None = None,
        wait_for_stream: torch.Stream | None = None,
        wait_for_streams: Sequence[torch.Stream] | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        """Launch a scheduled step asynchronously in its slot context and stream."""
        slot = self.slots[model_id]
        runner = slot.model_runner
        stream = self._slot_stream(slot)
        if wait_for_stream is not None and wait_for_stream is not stream:
            stream.wait_stream(wait_for_stream)
        if wait_for_streams:
            for other in wait_for_streams:
                if other is not stream:
                    stream.wait_stream(other)
        timing = (
            self.step_timer.measure(telemetry)
            if telemetry is not None
            else nullcontext()
        )
        with (
            use_slot_context(slot.spec, slot.lane_id),
            stream,
            timing as set_graph_stats,
        ):
            output = runner.execute_model(scheduler_output)
            if output is None:
                output = runner.sample_tokens(None)
            if set_graph_stats is not None:
                if isinstance(output, AsyncOutput):
                    set_graph_stats(output.model_runner_output.cudagraph_stats)
                elif isinstance(output, ModelRunnerOutput):
                    set_graph_stats(output.cudagraph_stats)
            if slot.memory.backend != "static":
                # Keep a dedicated per-slot event on compute_stream so it covers
                # postprocess_sampled() and never aliases a live AsyncOutput.copy_event.
                if slot.last_step_end_event is None:
                    slot.last_step_end_event = torch.Event(device=self.device)
                slot.last_step_end_event.record()
        assert isinstance(output, (ModelRunnerOutput, AsyncModelRunnerOutput))
        return output

    def run_slot_step(
        self,
        model_id: str,
        scheduler_output: "SchedulerOutput",
        *,
        telemetry: StepTelemetry | None = None,
    ) -> ModelRunnerOutput:
        """Execute a scheduled step and synchronize its model runner output."""
        output = self.launch_slot_step(model_id, scheduler_output, telemetry=telemetry)
        if isinstance(output, AsyncModelRunnerOutput):
            output = output.get_output()
        assert isinstance(output, ModelRunnerOutput)
        return output

    def close(self) -> None:
        """Release the runners and shared runtime after all slot work stops."""
        if get_ident() != self._owner_thread:
            raise RuntimeError("Coop worker must be closed by its owner thread")
        self._cleanup.close()


def _warmup_slot(slot: WorkerModelSlot) -> None:
    from vllm.v1.worker.gpu.warmup import run_kv_cache_sizing_warmup

    runner = slot.model_runner
    # Mixed warmup needs a two-token prompt and room for a decode token.
    if runner.max_model_len > 2 and runner.max_num_tokens >= 3:
        run_kv_cache_sizing_warmup(runner, runner.execute_model, runner.sample_tokens)
    num_tokens = min(runner.max_num_reqs, runner.max_num_tokens)
    _, sample_hidden_states = runner._dummy_run(num_tokens, skip_eplb=True)
    runner._dummy_sampler_run(hidden_states=sample_hidden_states)


def _shutdown_slot(slot: WorkerModelSlot) -> None:
    from vllm.model_executor.model_loader.base_loader import unbind_model_loader

    runner = slot.model_runner
    with (
        torch.accelerator.device_index(runner.device.index),
        use_slot_context(slot.spec, slot.lane_id),
    ):
        unbind_model_loader(getattr(runner, "model", None))
        runner.shutdown()
