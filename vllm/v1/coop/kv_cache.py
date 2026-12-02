# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from vllm import envs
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
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache, pad_kv_cache_segments

if TYPE_CHECKING:
    from vllm.v1.coop.config import CoopConfig, SlotSpec
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


class CommittedBlockGate:
    """Keep the unmapped suffix out of the native block pool's free queue."""

    def __init__(self, pool: "BlockPool", committed_blocks: int) -> None:
        self._pool = pool
        self.committed_blocks = pool.num_gpu_blocks
        self.resize(committed_blocks)

    @property
    def usable_blocks(self) -> int:
        return max(self.committed_blocks - 1, 0)

    def reclaimable_tail_target(self, min_blocks: int, headroom_blocks: int = 0) -> int:
        """Return the smallest safe committed prefix covering all live blocks."""
        highest_live = 0
        for idx in range(self.committed_blocks - 1, 0, -1):
            if self._pool.blocks[idx].ref_cnt > 0:
                highest_live = idx + 1
                break
        target = max(min_blocks, highest_live + headroom_blocks)
        return min(self.committed_blocks, target)

    def resize(self, committed_blocks: int) -> None:
        if not 0 <= committed_blocks <= self._pool.num_gpu_blocks:
            raise ValueError(f"Invalid committed KV block count {committed_blocks}")
        old = self.committed_blocks
        if committed_blocks < old:
            tail = self._pool.blocks[committed_blocks:old]
            if any(block.ref_cnt for block in tail):
                raise ValueError("Cannot hide KV cache blocks that are in use")
            # Evict any cached-only prefix entries before hiding tail blocks
            # so prefix matching never hits unmapped VMM pages.
            for block in tail:
                self._pool._maybe_evict_cached_block(block)
            self._pool.touch(tail)
        elif committed_blocks > old:
            released = self._pool.blocks[old:committed_blocks]
            self._pool.free_blocks(released)
            # Place newly grown high-index blocks at the back of the free queue
            # so low-index blocks are allocated first and tail granules stay free.
            queue = self._pool.free_block_queue
            for block in released:
                if (
                    not block.is_null
                    and block.ref_cnt == 0
                    and block.prev_free_block is not None
                ):
                    queue.remove(block)
                    queue.append(block)
        self.committed_blocks = committed_blocks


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
    return split_slot_cache_budget(config, budget)


def split_slot_cache_budget(config: "CoopConfig", budget: int) -> dict[str, int]:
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
    spec: "SlotSpec", runner: "GPUModelRunner", *, prefer_block_compact: bool = False
) -> tuple[dict[str, KVCacheLayerConfig], list[KVCacheGroup]]:
    cfg = spec.vllm_config
    current_platform.update_block_size_for_backend(cfg)
    layers = runner.get_kv_cache_layer_configs()
    mamba_block_size = resolve_mamba_block_size(cfg, [layers])
    if mamba_block_size is not None:
        cfg.cache_config.mamba_block_size = mamba_block_size
        layers = runner.get_kv_cache_layer_configs()

    layouts = get_supported_kv_cache_layouts(get_current_attn_backends(cfg))
    if prefer_block_compact and envs.VLLM_KV_CACHE_LAYOUT is None:
        layouts = [layout for layout in layouts if layout.is_block_compact] or layouts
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


def _align_capacity_for_non_compact(
    spec: "SlotSpec",
    layers: dict[str, KVCacheLayerConfig],
    groups: list[KVCacheGroup],
    worker_cache: KVCacheConfig,
    scheduler_cache: KVCacheConfig,
    granule: int,
) -> tuple[KVCacheConfig, KVCacheConfig]:
    """Align VA block capacity so every non-compact segment starts on a granule.

    For uniform-stride non-block-compact layouts such as LHBNC ([L, H, B, N, C]),
    each segment spans ``capacity_blocks * block_stride`` bytes. Aligning
    ``capacity_blocks`` down to ``granule // gcd(granule, block_stride)`` keeps
    every segment offset granule-aligned so ``shrink_segments_`` never shares a
    boundary granule across adjacent segments while preserving native strides.
    """
    device_tensors = [t for t in worker_cache.kv_cache_tensors if not t.host_resident]
    block_strides = {t.block_stride for t in device_tensors}
    if len(block_strides) != 1:
        raise ValueError(
            f"Coop slot {spec.model_id!r} has heterogeneous block strides "
            f"{sorted(block_strides)} under non-block-compact VMM layout"
        )
    stride = block_strides.pop()
    block_align = granule // math.gcd(granule, stride)
    aligned_blocks = (worker_cache.num_blocks // block_align) * block_align
    if aligned_blocks < block_align:
        raise ValueError(
            f"Coop slot {spec.model_id!r} capacity {worker_cache.num_blocks} blocks "
            f"is below granule alignment period {block_align} for VMM"
        )
    if aligned_blocks != worker_cache.num_blocks:
        total_size = device_tensors[0].size
        if total_size % worker_cache.num_blocks != 0:
            raise ValueError(
                f"Coop slot {spec.model_id!r} KV size {total_size} is not divisible "
                f"by {worker_cache.num_blocks} blocks"
            )
        bytes_per_block = total_size // worker_cache.num_blocks
        worker_cache, scheduler_cache = plan_slot_kv_cache(
            spec, layers, groups, aligned_blocks * bytes_per_block
        )
    if (worker_cache.num_blocks * stride) % granule != 0:
        raise ValueError(
            f"Coop slot {spec.model_id!r} aligned capacity {worker_cache.num_blocks} "
            f"does not produce granule-aligned segments for granule={granule}"
        )
    return worker_cache, scheduler_cache


def compute_working_set_blocks(
    spec: "SlotSpec",
    groups: list[KVCacheGroup],
    cache: ExtensibleKVCache,
    required_blocks: int,
    initial_bytes: int,
) -> int:
    """Compute a lean initial working-set block count for on-demand VMM commit."""
    cfg = spec.vllm_config
    max_seqs = max(cfg.scheduler_config.max_num_seqs, 1)
    per_req_blocks = sum(
        group.max_allocated_blocks_per_request(cfg) for group in groups
    )
    target = max(required_blocks * 2, 1 + 2 * max_seqs * max(per_req_blocks, 1))
    cap_bytes = min(initial_bytes, 4 << 30)
    capped_blocks = cache.blocks_within(cap_bytes)
    ws_blocks = max(required_blocks, min(target, capped_blocks))
    # Expose all logical blocks backed by the rounded physical VMM chunk(s) so
    # CommittedBlockGate never hides already-mapped tail blocks.
    max_initial_blocks = cache.blocks_within(initial_bytes)
    chunk_backed = cache.blocks_within(cache.physical_bytes_for(ws_blocks))
    return min(max_initial_blocks, max(ws_blocks, chunk_backed))


def plan_extensible_cache(
    spec: "SlotSpec",
    layers: dict[str, KVCacheLayerConfig],
    groups: list[KVCacheGroup],
    *,
    capacity_bytes: int,
    initial_bytes: int,
    device: torch.device,
    granule: int,
    initial_kv_mode: str = "eager",
) -> tuple[KVCacheConfig, KVCacheConfig, int, int]:
    worker_cache, scheduler_cache = plan_slot_kv_cache(
        spec, layers, groups, capacity_bytes
    )
    if not worker_cache.kv_cache_tensors:
        raise ValueError(f"Coop slot {spec.model_id!r} has no device KV backing")
    cfg = spec.vllm_config
    layout = cfg.cache_config.get_resolved_kv_cache_layout()
    if layout.is_block_compact:
        worker_cache = pad_kv_cache_segments(worker_cache, layout, granule)
    elif not layout.is_block_outermost:
        worker_cache, scheduler_cache = _align_capacity_for_non_compact(
            spec, layers, groups, worker_cache, scheduler_cache, granule
        )
    cache = ExtensibleKVCache(
        worker_cache,
        device,
        layout,
        shrinkable=True,
        min_granularity=granule,
    )
    try:
        if any(offset % granule != 0 for offset in cache.segment_offsets):
            raise ValueError(
                f"Coop slot {spec.model_id!r} VMM segments are not aligned to "
                f"granule={granule} under layout {layout.name}"
            )
        max_initial_blocks = cache.blocks_within(initial_bytes)
        required_blocks = max(
            cache.min_committed_blocks,
            1 + sum(group.max_allocated_blocks_per_request(cfg) for group in groups),
        )
        if max_initial_blocks < required_blocks:
            raise ValueError(
                f"Coop slot {spec.model_id!r} needs {required_blocks} committed "
                f"KV blocks but {initial_bytes} bytes can back only "
                f"{max_initial_blocks}"
            )
        if initial_kv_mode == "working_set":
            initial_blocks = min(
                max_initial_blocks,
                compute_working_set_blocks(
                    spec, groups, cache, required_blocks, initial_bytes
                ),
            )
        else:
            initial_blocks = max_initial_blocks
    finally:
        cache.free()
    return worker_cache, scheduler_cache, initial_blocks, required_blocks


def commit_vmm_growth(cache: ExtensibleKVCache, blocks: int) -> None:
    """Roll back a failed multi-segment commit without touching the old prefix."""
    tensor = cache.buffer
    reservation = tensor._buffer
    first_new_chunk = len(reservation._handles)
    old_segments = tensor._committed
    old_blocks = cache.num_committed_blocks
    try:
        cache.commit(blocks)
        end = torch.Event(device=tensor.device)
        end.record()
        end.synchronize()
    except (RuntimeError, ValueError):
        new_chunks = reservation._handles[first_new_chunk:]
        if new_chunks:
            torch.accelerator.synchronize(tensor.device)
            driver = reservation._driver
            for handle, offset, size in reversed(new_chunks):
                driver.unmap(reservation.base_ptr + offset, size)
                driver.release(handle)
                granule = reservation.granularity
                reservation._mapped_granules.difference_update(
                    range(offset // granule, (offset + size) // granule)
                )
            del reservation._handles[first_new_chunk:]
        tensor._committed = old_segments
        cache.num_committed_blocks = old_blocks
        raise
