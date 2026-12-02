# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from math import fsum
from typing import Literal

from pydantic import Field

from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.config.utils import config


@config(frozen=True)
class SlotSpec:
    """Configuration owned by a single model slot."""

    model_id: str = Field(min_length=1)
    """Routing name unique among configured slots."""
    vllm_config: VllmConfig = Field()
    """Fresh native configuration owned by this slot."""
    max_queued_reqs: int = Field(default=64, gt=0)
    """Maximum number of admitted requests, including running requests."""
    static_cache_fraction: float | None = Field(default=None, gt=0, le=1)
    """Share of the startup cache budget. Unspecified slots split the remainder."""
    min_kv_fraction: float | None = Field(default=None, ge=0, le=1)
    """Minimum share of the total KV budget protected from active VMM shrinking."""
    gpu_time_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    """Relative GPU-time share used by `scheduling_policy='gpu_time_drr'`."""
    stream_priority: int = Field(default=0, ge=-1, le=0)
    """Hardware stream priority (`-1` for high priority, `0` for normal)."""


@config(frozen=True)
class CoopConfig:
    """Fixed model slots for single-device execution.

    All slots share one physical GPU; `assigned_physical_gpu_ids` is set
    process-wide by vLLM's platform layer and cannot be changed to a different
    GPU later in the same process.
    """

    slots: tuple[SlotSpec, ...] = Field(min_length=1)
    """Model slots in round-robin order."""
    device_soft_limit_bytes: int = Field(gt=0)
    """Soft limit on device-visible memory use, in bytes."""
    safety_margin_bytes: int = Field(default=2 << 30, ge=0)
    """Headroom reserved outside the static cache budget, in bytes."""
    async_pipeline: bool = Field(default=False)
    """Overlap peer slot scheduling and output processing with GPU execution."""
    elastic_mode: Literal["static", "idle_reclaim", "shared_vmm"] = Field(
        default="static"
    )
    """KV cache sharing policy across slots (`static`, `idle_reclaim`, `shared_vmm`)."""
    elastic_backend: Literal["auto", "vmm", "rebuild"] = Field(default="auto")
    """Backing mechanism for elastic KV caches (`auto` probes VMM first)."""
    reclaim_idle_after_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    """Minimum idle time in milliseconds before reclaiming an idle slot."""
    active_shrink_headroom_blocks: int = Field(default=2, ge=0)
    """Free tail blocks kept above live blocks during active VMM shrinking."""
    spatial_mode: Literal["off", "auto", "complementary", "concurrent"] = Field(
        default="off"
    )
    """Multi-stream spatial mode (`off`, `auto`, `complementary`, `concurrent`)."""
    spatial_min_speedup_ratio: float = Field(default=1.02, gt=0, allow_inf_nan=False)
    """Minimum probe speedup ratio required for `spatial_mode='auto'` to enable."""
    scheduling_policy: Literal["round_robin", "gpu_time_drr"] = Field(
        default="round_robin"
    )
    """Cross-slot dispatch policy (`round_robin` or EWMA `gpu_time_drr`)."""
    graph_pool_mode: Literal["shared", "per_slot"] = Field(default="shared")
    """CUDA/HIP Graph memory pool sharing (`shared` global or `per_slot` isolated)."""
    peer_aware_chunk_tokens: int | None = Field(default=None, gt=0)
    """Optional total scheduled token cap per step when a peer slot is decoding."""
    vmm_rebalance_cooldown_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    """Minimum milliseconds before shrinking a slot that was just rebalanced."""
    vmm_tail_compaction: bool = Field(default=False)
    """Relocate stray live tail blocks into low free blocks before VMM shrink."""
    weight_elasticity: Literal["resident", "sleep_cpu"] = Field(default="resident")
    """Idle model weight residency (`resident` or CPU-offloaded `sleep_cpu`)."""
    offload_weights_after_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    """Idle time in milliseconds after KV reclaim before offloading slot weights."""
    enable_step_telemetry: bool = Field(default=False)
    """Record per-step GPU timing events and Graph stats (auto-enabled for DRR)."""
    initial_kv_mode: Literal["eager", "working_set"] = Field(default="eager")
    """Initial VMM KV commit policy (`eager` fills split budget; `working_set`
    commits on demand and is the default in `load_coop_config`)."""
    vmm_chunk_bytes: int | None = Field(default=None, gt=0)
    """Optional coarse physical VMM allocation chunk size in bytes (e.g. 16 MiB)."""
    max_concurrent_slots: int | None = Field(default=None, gt=0)
    """Maximum number of slots concurrently in flight (defaults to min(N, 2))."""
    max_concurrent_prefills: int | None = Field(default=None, gt=0)
    """Optional cap on simultaneously in-flight prefill slots for co-scheduling."""

    def __post_init__(self) -> None:
        if self.safety_margin_bytes >= self.device_soft_limit_bytes:
            raise ValueError(
                "safety_margin_bytes must be below device_soft_limit_bytes"
            )
        if self.elastic_mode == "shared_vmm" and self.elastic_backend == "rebuild":
            raise ValueError("shared_vmm requires elastic_backend='auto' or 'vmm'")
        if self.spatial_mode != "off" and not self.async_pipeline:
            raise ValueError("spatial_mode requires async_pipeline=True")
        if self.spatial_mode == "concurrent" and self.graph_pool_mode != "per_slot":
            has_graphs = sum(
                1
                for slot in self.slots
                if slot.vllm_config.compilation_config.cudagraph_mode
                != CUDAGraphMode.NONE
            )
            if has_graphs > 1:
                raise ValueError(
                    "spatial_mode='concurrent' with multiple Graph slots requires "
                    "graph_pool_mode='per_slot'"
                )

        fractions = [
            slot.static_cache_fraction
            for slot in self.slots
            if slot.static_cache_fraction is not None
        ]
        assigned_fraction = fsum(fractions)
        if assigned_fraction > 1:
            raise ValueError("static_cache_fraction values must sum to at most 1")
        if assigned_fraction == 1 and len(fractions) < len(self.slots):
            raise ValueError("No cache budget remains for slots without a fraction")
        min_fractions = [
            slot.min_kv_fraction
            for slot in self.slots
            if slot.min_kv_fraction is not None
        ]
        if fsum(min_fractions) > 1:
            raise ValueError("min_kv_fraction values must sum to at most 1")
        if self.weight_elasticity != "resident" and self.elastic_mode == "static":
            raise ValueError("weight_elasticity requires elastic_mode != 'static'")

        prefix_algos = {
            slot.vllm_config.cache_config.prefix_caching_hash_algo
            for slot in self.slots
            if slot.vllm_config.cache_config.enable_prefix_caching
        }
        if len(prefix_algos) > 1:
            raise ValueError(
                "Coop slots with prefix caching must agree on prefix_caching_hash_algo"
            )

        first = self.slots[0].vllm_config
        model_ids: set[str] = set()
        owned_configs: set[int] = set()
        for slot in self.slots:
            if slot.model_id in model_ids:
                raise ValueError(f"Duplicate model_id {slot.model_id!r}")
            model_ids.add(slot.model_id)
            cfg = slot.vllm_config
            for owned in (
                cfg,
                cfg.model_config,
                cfg.cache_config,
                cfg.parallel_config,
                cfg.scheduler_config,
                cfg.compilation_config,
                cfg.compilation_config.static_forward_context,
            ):
                if id(owned) in owned_configs:
                    raise ValueError(
                        f"Slot {slot.model_id!r} shares mutable configuration"
                    )
                owned_configs.add(id(owned))

            reason = _unsupported_configuration(cfg)
            if reason is not None:
                raise ValueError(f"Slot {slot.model_id!r}: {reason}")
            if (
                cfg.compilation_config.cudagraph_mm_encoder
                and self.graph_pool_mode != "per_slot"
            ):
                raise ValueError(
                    f"Slot {slot.model_id!r}: cudagraph_mm_encoder requires "
                    "graph_pool_mode='per_slot'"
                )
            if (
                cfg.parallel_config.assigned_physical_gpu_ids
                != first.parallel_config.assigned_physical_gpu_ids
            ):
                raise ValueError("All slots must use the same GPU selection")
            if (
                cfg.kernel_config.ir_op_priority != first.kernel_config.ir_op_priority
                or cfg.compilation_config.ir_enable_torch_wrap
                != first.compilation_config.ir_enable_torch_wrap
                or cfg.parallel_config.distributed_timeout_seconds
                != first.parallel_config.distributed_timeout_seconds
            ):
                raise ValueError("All slots must agree on IR and distributed settings")


def _unsupported_configuration(cfg: VllmConfig) -> str | None:
    model = cfg.model_config
    parallel = cfg.parallel_config
    scheduler = cfg.scheduler_config
    compilation = cfg.compilation_config
    cache = cfg.cache_config
    offload = cfg.offload_config

    if cfg.device_config.device_type != "cuda":
        return "Coop requires a CUDA or ROCm device"
    if (
        parallel.world_size_across_dp != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.distributed_executor_backend != "uni"
        or (
            parallel.assigned_physical_gpu_ids is not None
            and len(parallel.assigned_physical_gpu_ids) != 1
        )
    ):
        return "Coop requires a single GPU rank with the uniprocess executor"
    if (
        model is None
        or model.runner_type != "generate"
        or model.is_encoder_decoder
        or model.is_diffusion
    ):
        return "Coop requires a decoder-only autoregressive model"
    mm = model.multimodal_config
    if mm is not None and mm.enable_mm_embeds:
        return "Coop does not support precomputed multimodal embeddings"
    if compilation.mode not in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE):
        return "Coop supports only CompilationMode.NONE or VLLM_COMPILE"
    if model.enforce_eager:
        if compilation.cudagraph_mode != CUDAGraphMode.NONE:
            return "enforce_eager requires CUDAGraphMode.NONE"
    elif compilation.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ):
        return f"Coop does not support cudagraph_mode={compilation.cudagraph_mode}"
    elif (
        compilation.mode == CompilationMode.NONE
        and compilation.cudagraph_mode.has_piecewise_cudagraphs()
        and not compilation.use_breakable_cudagraph
    ):
        return (
            "Piecewise CUDA Graphs require CompilationMode.VLLM_COMPILE or "
            "use_breakable_cudagraph=True"
        )
    if model.max_model_len <= 0 or model.original_max_model_len == -1:
        return "Coop requires a fixed positive max_model_len"
    if (
        scheduler.scheduler_cls is not None
        or scheduler.prefill_schedule_interval != 1
    ):
        return "Coop requires the native scheduler and prefill interval 1"
    if (
        scheduler.max_num_scheduled_tokens is not None
        and scheduler.max_num_scheduled_tokens > scheduler.max_num_batched_tokens
    ):
        return "max_num_scheduled_tokens must not exceed max_num_batched_tokens"
    if cache.enable_extensible_kv_cache:
        return (
            "Coop manages VMM KV caches directly; leave "
            "enable_extensible_kv_cache=False"
        )
    if (
        cache.kv_cache_memory_bytes is not None
        or cache.num_gpu_blocks_override is not None
    ):
        return "Coop manages the KV budget and does not accept per-slot cache overrides"
    if compilation.static_forward_context or cache.num_gpu_blocks is not None:
        return "Coop requires a configuration that has not been used to start a runner"

    features = (
        ("LoRA", cfg.lora_config is not None),
        ("speculative decoding", cfg.speculative_config is not None),
        ("sleep mode", model.enable_sleep_mode),
        ("microbatching", parallel.use_ubatching),
        ("expert parallelism", parallel.enable_expert_parallel),
        (
            "KV or encoder cache transfer",
            cfg.kv_transfer_config is not None or cfg.ec_transfer_config is not None,
        ),
        (
            "weight offloading",
            offload.offload_backend != "auto"
            or offload.uva.cpu_offload_gb > 0
            or offload.prefetch.offload_group_size > 0,
        ),
    )
    for feature, enabled in features:
        if enabled:
            return f"Coop does not support {feature}"
    return None
