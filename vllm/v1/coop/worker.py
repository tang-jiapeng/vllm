# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from threading import Lock, get_ident
from traceback import clear_frames
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    model_parallel_is_initialized,
)
from vllm.ir import enable_torch_wrap
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.kv_cache import (
    get_slot_cache_budgets,
    plan_slot_kv_cache,
    prepare_slot_cache_layout,
    validate_shared_mamba_ssu,
)
from vllm.v1.coop.slot import WorkerModelSlot
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
    reset_workspace_manager,
    use_workspace_lane,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)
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
        try:
            if (
                torch.distributed.is_initialized()
                or model_parallel_is_initialized()
                or is_workspace_manager_initialized()
            ):
                raise RuntimeError("Coop requires an uninitialized process runtime")
            self._init_runtime(config)
            self._compute_stream = torch.accelerator.current_stream(self.device)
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

    def _load_slots(self, config: CoopConfig) -> None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        self._cleanup.callback(self.slots.clear)
        for lane_id, spec in enumerate(config.slots):
            with use_slot_context(spec, lane_id):
                set_random_seed(spec.vllm_config.model_config.seed)
                runner = GPUModelRunner(spec.vllm_config, self.device)
                slot = WorkerModelSlot(spec, lane_id, runner)
                self._cleanup.callback(_shutdown_slot, slot)
                logger.info(
                    "Loading Coop slot %r on workspace lane %d", spec.model_id, lane_id
                )
                runner.load_model()
                self.slots[spec.model_id] = slot

    def _initialize_kv_caches(self, config: CoopConfig) -> None:
        layouts = {}
        transient_peak = 0
        for model_id, slot in self.slots.items():
            runner = slot.model_runner
            with use_slot_context(slot.spec, slot.lane_id):
                layouts[model_id] = prepare_slot_cache_layout(slot.spec, runner)
                torch.accelerator.reset_peak_memory_stats(self.device)
                runner.profile_run()
                _, _, stats = self._log_memory(f"profile {model_id!r}")
            # Track allocated activation delta; safety_margin_bytes absorbs
            # caching-allocator reservation growth checked after KV init/warmup.
            transient_peak = max(
                transient_peak,
                stats["allocated_bytes.all.peak"]
                - stats["allocated_bytes.all.current"],
            )

        validate_shared_mamba_ssu(
            (slot.spec, layouts[model_id][0].values())
            for model_id, slot in self.slots.items()
        )
        torch.accelerator.empty_cache()
        free, total, _ = self._log_memory("before KV allocation")
        budgets = get_slot_cache_budgets(
            config,
            free_bytes=free,
            total_bytes=total,
            transient_peak_bytes=transient_peak,
        )
        limit = min(config.device_soft_limit_bytes, total)

        # Check each model's minimum capacity before allocating any of the caches.
        for model_id, slot in self.slots.items():
            with use_slot_context(slot.spec, slot.lane_id):
                slot.kv_cache_config, slot.scheduler_kv_cache_config = (
                    plan_slot_kv_cache(slot.spec, *layouts[model_id], budgets[model_id])
                )

        torch.accelerator.reset_peak_memory_stats(self.device)
        for model_id, slot in self.slots.items():
            with use_slot_context(slot.spec, slot.lane_id):
                self._allocate_slot_cache(slot, budgets[model_id])
        self._check_memory_limit("after KV allocation", limit)

        for model_id, slot in self.slots.items():
            with use_slot_context(slot.spec, slot.lane_id):
                torch.accelerator.reset_peak_memory_stats(self.device)
                _warmup_slot(slot)
                self._check_memory_limit(f"warmup {model_id!r}", limit)

    def _allocate_slot_cache(self, slot: WorkerModelSlot, budget: int) -> None:
        runner = slot.model_runner
        cache = slot.kv_cache_config
        assert cache is not None
        runner.initialize_kv_cache(cache)
        if cache.needs_kv_cache_zeroing:
            runner._init_kv_zero_meta()

        # Multiple layer views and tensor descriptors can share one allocation.
        storage_bytes = {}
        for tensor in runner.kv_caches:
            storage = tensor.untyped_storage()
            storage_bytes[storage.data_ptr()] = storage.nbytes()
        backing_bytes = sum(storage_bytes.values())
        model_id = slot.spec.model_id
        if backing_bytes > budget:
            raise ValueError(
                f"Coop slot {model_id!r} allocated {backing_bytes} KV cache bytes "
                f"with a budget of {budget} bytes"
            )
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

    def run_slot_step(
        self, model_id: str, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput:
        """Execute a scheduled step in its slot context and compute stream."""
        slot = self.slots[model_id]
        runner = slot.model_runner
        with use_slot_context(slot.spec, slot.lane_id), self._compute_stream:
            output = runner.execute_model(scheduler_output)
            if output is None:
                output = runner.sample_tokens(None)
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
