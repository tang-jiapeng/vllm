# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.config.mamba import MambaBackendEnum
from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
    get_pipeline_stages,
    resolve_mamba_block_size,
)
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
    update_kv_cache_capacity,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)

if TYPE_CHECKING:
    from vllm.v1.coop.config import CoopConfig, SlotSpec
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def get_slot_cache_budgets(
    config: "CoopConfig",
    *,
    free_bytes: int,
    total_bytes: int,
    transient_peak_bytes: int,
) -> dict[str, int]:
    used_bytes = total_bytes - free_bytes
    limit_bytes = min(config.device_soft_limit_bytes, total_bytes)
    budget = (
        limit_bytes - used_bytes - transient_peak_bytes - config.safety_margin_bytes
    )
    if budget <= 0:
        models = ", ".join(repr(slot.model_id) for slot in config.slots)
        raise ValueError(
            f"Coop slots {models} have no KV cache budget ({budget} bytes): "
            f"limit={limit_bytes}, used={used_bytes}, "
            f"transient_peak={transient_peak_bytes}, "
            f"safety_margin={config.safety_margin_bytes} bytes"
        )

    budgets = {
        slot.model_id: int(budget * slot.static_cache_fraction)
        for slot in config.slots
        if slot.static_cache_fraction is not None
    }
    unspecified = len(config.slots) - len(budgets)
    if unspecified:
        share = (budget - sum(budgets.values())) // unspecified
        budgets.update(
            (slot.model_id, share)
            for slot in config.slots
            if slot.static_cache_fraction is None
        )
    for model_id, slot_budget in budgets.items():
        if slot_budget <= 0:
            raise ValueError(
                f"Coop slot {model_id!r} received a KV cache budget of "
                f"{slot_budget} bytes out of {budget} bytes"
            )
    return budgets


def prepare_slot_cache_layout(
    spec: "SlotSpec", runner: "GPUModelRunner"
) -> tuple[dict[str, KVCacheLayerConfig], list[KVCacheGroup]]:
    cfg = spec.vllm_config
    current_platform.update_block_size_for_backend(cfg)
    layers = runner.get_kv_cache_layer_configs()
    mamba_block_size = resolve_mamba_block_size(cfg, [layers])
    if mamba_block_size is not None:
        cfg.cache_config.mamba_block_size = mamba_block_size
        layers = runner.get_kv_cache_layer_configs()

    layouts = get_supported_kv_cache_layouts(get_current_attn_backends(cfg))
    resolve_kv_cache_layout(cfg, [[layout.name for layout in layouts]], layers.values())
    groups = get_global_kv_cache_groups(cfg, [layers])
    if any(group.host_resident for group in groups):
        raise ValueError(f"Coop slot {spec.model_id!r} requires device-only KV storage")
    cfg.adjust_dcp_kv_cache_interleave_size(groups)
    return layers, groups


def validate_shared_mamba_ssu(
    slots: Iterable[tuple["SlotSpec", Iterable[KVCacheLayerConfig]]],
) -> None:
    # Only Mamba2 initializes the process-wide SSU backend and ReplaySSM kernel.
    settings = {}
    for slot, layers in slots:
        if not any(
            isinstance(layer.spec, MambaSpec)
            and layer.spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
            for layer in layers
        ):
            continue
        cfg = slot.vllm_config
        mamba = cfg.mamba_config
        settings[slot.model_id] = (
            mamba.backend,
            mamba.enable_stochastic_rounding,
            mamba.stochastic_rounding_philox_rounds,
            mamba.ssu_algorithm,
            mamba.backend == MambaBackendEnum.FLASHINFER
            and cfg.cache_config.use_replayssm,
        )
    if len(set(settings.values())) > 1:
        models = ", ".join(repr(model_id) for model_id in settings)
        raise ValueError(f"Coop slots {models} must agree on Mamba2 SSU settings")


def plan_slot_kv_cache(
    spec: "SlotSpec",
    layers: dict[str, KVCacheLayerConfig],
    groups: list[KVCacheGroup],
    budget: int,
) -> tuple[KVCacheConfig, KVCacheConfig]:
    cfg = spec.vllm_config
    cache = cfg.cache_config
    # The native ROCm allocator rounds the backing up to a 4 KiB page.
    usable_budget = budget // 4096 * 4096 if current_platform.is_rocm() else budget
    try:
        configs = get_kv_cache_configs(cfg, [layers], [usable_budget], groups)
    except ValueError as error:
        raise ValueError(
            f"Coop slot {spec.model_id!r} cannot plan KV cache with "
            f"{usable_budget} usable bytes of its {budget}-byte budget: {error}"
        ) from error
    (worker_cache,) = configs
    worker_cache.kv_cache_layout = cache.kv_cache_layout
    scheduler_cache = generate_scheduler_kv_cache_config(configs)
    cache.num_gpu_blocks = scheduler_cache.num_blocks
    if groups:
        prefix_block_sizes = [
            group.block_size for group in groups if group.prefix_cacheable
        ]
        cache.block_size = min(
            prefix_block_sizes or [group.block_size for group in groups]
        )
        update_kv_cache_capacity(cfg, scheduler_cache)
    cfg.validate_block_size()

    scheduler_block_size, cache.hash_block_size = resolve_kv_cache_block_sizes(
        scheduler_cache, cfg
    )
    cache.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
        scheduler_cache, cfg, scheduler_block_size, cache.hash_block_size
    )
    pipeline_stages = get_pipeline_stages(cfg, configs)
    for planned_cache in (worker_cache, scheduler_cache):
        planned_cache.hash_block_size = cache.hash_block_size
        planned_cache.cache_hit_alignment_tokens = cache.cache_hit_alignment_tokens
        planned_cache.pipeline_stages = pipeline_stages
    return worker_cache, scheduler_cache
