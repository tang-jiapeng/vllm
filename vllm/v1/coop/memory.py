# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import ceil
from time import monotonic
from types import MappingProxyType
from typing import TYPE_CHECKING

from vllm.v1.coop.slot import CacheBackend, EngineModelSlot, SlotState
from vllm.v1.kv_cache_interface import AttentionSpec

if TYPE_CHECKING:
    from vllm.v1.coop.worker import CoopMultiModelWorker


@dataclass(frozen=True)
class DeviceMemory:
    """A driver and allocator sample with overlapping counters."""

    device_free_bytes: int
    device_total_bytes: int
    torch_allocated_bytes: int
    torch_reserved_bytes: int

    @property
    def used_bytes(self) -> int:
        return self.device_total_bytes - self.device_free_bytes


@dataclass(frozen=True)
class MemoryLedgerSnapshot:
    """The cache budget and current physical charges in bytes."""

    device_memory: DeviceMemory
    device_limit_bytes: int
    non_cache_resident_bytes: int
    transient_peak_bytes: int
    safety_margin_bytes: int
    cache_budget: int
    available_cache_bytes: int
    slot_bytes: Mapping[str, int]


class GlobalMemoryLedger:
    """Own the physical KV budget on the engine owner thread."""

    def __init__(
        self,
        memory: DeviceMemory,
        *,
        device_soft_limit_bytes: int,
        non_cache_resident_bytes: int,
        transient_peak_bytes: int,
        safety_margin_bytes: int,
    ) -> None:
        self._memory = memory
        self._device_limit_bytes = min(
            device_soft_limit_bytes, memory.device_total_bytes
        )
        self._non_cache_resident_bytes = non_cache_resident_bytes
        self._transient_peak_bytes = transient_peak_bytes
        self._safety_margin_bytes = safety_margin_bytes
        self._cache_budget = (
            self._device_limit_bytes
            - non_cache_resident_bytes
            - transient_peak_bytes
            - safety_margin_bytes
        )
        if self._cache_budget <= 0:
            raise ValueError(
                f"No Coop KV cache budget ({self._cache_budget} bytes): "
                f"limit={self._device_limit_bytes}, "
                f"resident={non_cache_resident_bytes}, "
                f"transient_peak={transient_peak_bytes}, "
                f"safety_margin={safety_margin_bytes}"
            )
        self._slot_bytes: dict[str, int] = {}
        self._offloaded_weight_bytes: dict[str, int] = {}

    @property
    def cache_budget(self) -> int:
        return self._cache_budget

    @property
    def device_limit_bytes(self) -> int:
        return self._device_limit_bytes

    @property
    def available_cache_bytes(self) -> int:
        return self._cache_budget - sum(self._slot_bytes.values())

    def _check_increment(self, model_id: str, size_bytes: int) -> None:
        available = self.available_cache_bytes
        if not 0 <= size_bytes <= available:
            raise ValueError(
                f"Coop slot {model_id!r} cannot reserve {size_bytes} bytes "
                f"with {available} bytes available"
            )

    def reserve_slot(self, model_id: str, size_bytes: int) -> None:
        if model_id in self._slot_bytes:
            raise ValueError(f"Coop slot {model_id!r} already owns cache bytes")
        self._check_increment(model_id, size_bytes)
        self._slot_bytes[model_id] = size_bytes

    def release_slot(self, model_id: str) -> int:
        return self._slot_bytes.pop(model_id)

    def grant_slot(self, model_id: str, extra_bytes: int) -> None:
        current = self._slot_bytes[model_id]
        self._check_increment(model_id, extra_bytes)
        self._slot_bytes[model_id] = current + extra_bytes

    def shrink_slot(self, model_id: str, freed_bytes: int) -> None:
        current = self._slot_bytes[model_id]
        if not 0 <= freed_bytes <= current:
            raise ValueError(
                f"Coop slot {model_id!r} cannot release {freed_bytes} bytes "
                f"from {current} bytes"
            )
        self._slot_bytes[model_id] = current - freed_bytes

    def release_weight_bytes(self, model_id: str, freed_bytes: int) -> None:
        """Credit offloaded idle model weights into the shared cache budget."""
        if model_id in self._offloaded_weight_bytes:
            raise ValueError(f"Coop slot {model_id!r} weights are already offloaded")
        if freed_bytes < 0 or freed_bytes > self._non_cache_resident_bytes:
            raise ValueError(
                f"Coop slot {model_id!r} cannot release {freed_bytes} weight bytes"
            )
        self._offloaded_weight_bytes[model_id] = freed_bytes
        self._non_cache_resident_bytes -= freed_bytes
        self._cache_budget += freed_bytes

    def reserve_weight_bytes(self, model_id: str) -> int:
        """Reclaim shared budget when reloading a slot's offloaded weights."""
        size_bytes = self._offloaded_weight_bytes.get(model_id)
        if size_bytes is None:
            raise ValueError(f"Coop slot {model_id!r} has no offloaded weight charge")
        self._check_increment(model_id, size_bytes)
        self._offloaded_weight_bytes.pop(model_id)
        self._non_cache_resident_bytes += size_bytes
        self._cache_budget -= size_bytes
        return size_bytes

    def snapshot(self, memory: DeviceMemory | None = None) -> MemoryLedgerSnapshot:
        return MemoryLedgerSnapshot(
            device_memory=self._memory if memory is None else memory,
            device_limit_bytes=self._device_limit_bytes,
            non_cache_resident_bytes=self._non_cache_resident_bytes,
            transient_peak_bytes=self._transient_peak_bytes,
            safety_margin_bytes=self._safety_margin_bytes,
            cache_budget=self._cache_budget,
            available_cache_bytes=self.available_cache_bytes,
            slot_bytes=MappingProxyType(self._slot_bytes.copy()),
        )


@dataclass(frozen=True)
class ElasticStats:
    """Completed cache maintenance operations and their elapsed time."""

    active_backend: CacheBackend = "static"
    reclaim_count: int = 0
    rehydrate_count: int = 0
    active_shrink_count: int = 0
    compaction_count: int = 0
    compacted_blocks: int = 0
    weight_offload_count: int = 0
    weight_wake_count: int = 0
    total_reclaim_ms: float = 0.0
    total_rehydrate_ms: float = 0.0
    total_active_shrink_ms: float = 0.0
    total_weight_offload_ms: float = 0.0
    total_weight_wake_ms: float = 0.0
    last_freed_bytes: int = 0


def _block_shortfall(slot: EngineModelSlot, running_headroom_blocks: int) -> int:
    scheduler = slot.scheduler
    groups = scheduler.kv_cache_config.kv_cache_groups
    if not groups:
        return 0
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    if scheduler.waiting:
        cfg = slot.spec.vllm_config
        needed = 0
        for request in scheduler.waiting:
            tokens = request.num_tokens + 1
            for group in groups:
                cap = group.max_allocated_blocks_per_request(cfg)
                needed += min(ceil(tokens / group.block_size), cap)
        return max(0, needed - free)
    # Protect previously shrunk active slots before running decodes run out of blocks.
    if (
        slot.committed_block_gate is not None
        and scheduler.running
        and running_headroom_blocks > 0
        and free < running_headroom_blocks
    ):
        return max(running_headroom_blocks - free, len(scheduler.running))
    return 0


class VMMKVPoolController:
    """Coordinate idle reclaim, active VMM tail borrowing, and rebuild fallback."""

    def __init__(
        self,
        worker: "CoopMultiModelWorker",
        replace_scheduler: Callable[[EngineModelSlot], None],
        *,
        allow_active_shrink: bool = False,
        idle_after_ms: float = 0.0,
        active_headroom_blocks: int = 2,
        rebalance_cooldown_ms: float = 0.0,
        allow_tail_compaction: bool = False,
        weight_elasticity: str = "resident",
        offload_weights_after_ms: float = 0.0,
    ) -> None:
        assert worker.ledger is not None
        self.ledger = worker.ledger
        self._worker = worker
        self._replace_scheduler = replace_scheduler
        self._idle_seconds = idle_after_ms / 1000
        self._rebalance_cooldown_s = rebalance_cooldown_ms / 1000
        self._offload_weights_after_s = offload_weights_after_ms / 1000
        self._weight_elasticity = weight_elasticity
        self._active_headroom_blocks = active_headroom_blocks
        backend = next(iter(worker.slots.values())).memory.backend
        self._allow_active_shrink = allow_active_shrink and backend == "vmm"
        self._allow_tail_compaction = (
            allow_tail_compaction and self._allow_active_shrink
        )
        self.stats = ElasticStats(backend)

    def _memory(self, slot: EngineModelSlot):
        return self._worker.slots[slot.spec.model_id].memory

    def _min_protected_blocks(self, slot: EngineModelSlot, cache) -> int:
        floor = cache.min_committed_blocks
        if slot.spec.min_kv_fraction is not None:
            floor_bytes = int(self.ledger.cache_budget * slot.spec.min_kv_fraction)
            floor = max(floor, cache.blocks_within(floor_bytes))
        return floor

    def _supports_tail_compaction(self, slot: EngineModelSlot) -> bool:
        groups = slot.scheduler.kv_cache_config.kv_cache_groups
        if not groups:
            return False
        return all(
            all(isinstance(spec, AttentionSpec) for spec in group.distinct_specs)
            for group in groups
        )

    def compact_active_tail(self, slot: EngineModelSlot) -> int:
        """Relocate live high-index blocks into low free blocks to unlock VMM shrink."""
        if not self._allow_tail_compaction or not self._supports_tail_compaction(slot):
            return 0
        name = slot.spec.model_id
        worker_slot = self._worker.slots[name]
        mem = worker_slot.memory
        gate = slot.committed_block_gate
        cache = worker_slot.model_runner.extensible_kv_cache
        if mem.state is not SlotState.SERVING or gate is None or cache is None:
            return 0

        pool = slot.scheduler.kv_cache_manager.block_pool
        committed = gate.committed_blocks
        live_count = sum(1 for blk in pool.blocks[1:committed] if blk.ref_cnt > 0)
        min_floor = self._min_protected_blocks(slot, cache)
        desired = max(min_floor, 1 + live_count + self._active_headroom_blocks)
        if desired >= committed:
            return 0
        kept_bytes = cache.physical_bytes_for(desired)
        if kept_bytes >= cache.physical_bytes:
            return 0
        target = min(committed, cache.blocks_within(kept_bytes))
        if target >= committed:
            return 0

        live_high = [blk for blk in pool.blocks[target:committed] if blk.ref_cnt > 0]
        if not live_high:
            return 0
        free_low = [blk for blk in pool.blocks[1:target] if blk.ref_cnt == 0]
        if len(free_low) < len(live_high):
            return 0

        dst_blocks = free_low[: len(live_high)]
        move_map = {src.block_id: dst for src, dst in zip(live_high, dst_blocks)}
        src_ids = [src.block_id for src in live_high]
        dst_ids = [dst.block_id for dst in dst_blocks]

        coordinator = slot.scheduler.kv_cache_manager.coordinator
        managers = coordinator.single_type_managers
        affected_reqs: set[str] = set()
        for mgr in managers:
            for req_id, req_blocks in mgr.req_to_blocks.items():
                if any(blk.block_id in move_map for blk in req_blocks):
                    affected_reqs.add(req_id)

        req_block_updates: dict[str, tuple[list[int], ...]] = {}
        for req_id in affected_reqs:
            updated_groups: list[list[int]] = []
            for mgr in managers:
                updated_groups.append(
                    [
                        move_map.get(blk.block_id, blk).block_id
                        for blk in mgr.req_to_blocks[req_id]
                    ]
                )
            req_block_updates[req_id] = tuple(updated_groups)

        # Perform GPU block copy and device block-table update before mutating
        # host metadata so a device failure leaves host state intact.
        self._worker.compact_vmm_blocks(name, src_ids, dst_ids, req_block_updates)

        for dst in dst_blocks:
            pool._maybe_evict_cached_block(dst)
        for src in live_high:
            pool._maybe_evict_cached_block(src)

        saved_refs = [src.ref_cnt for src in live_high]
        pool.touch(dst_blocks)
        for dst, ref_cnt in zip(dst_blocks, saved_refs):
            dst.ref_cnt = ref_cnt

        for mgr in managers:
            for req_id in affected_reqs:
                req_blocks = mgr.req_to_blocks[req_id]
                first_moved: int | None = None
                for idx, blk in enumerate(req_blocks):
                    replacement = move_map.get(blk.block_id)
                    if replacement is not None:
                        req_blocks[idx] = replacement
                        if first_moved is None:
                            first_moved = idx
                if first_moved is not None and req_id in mgr.num_cached_block:
                    mgr.num_cached_block[req_id] = min(
                        mgr.num_cached_block[req_id], first_moved
                    )

        for src in live_high:
            src.ref_cnt = 1
        pool.free_blocks(live_high)

        self.stats = replace(
            self.stats,
            compaction_count=self.stats.compaction_count + 1,
            compacted_blocks=self.stats.compacted_blocks + len(live_high),
        )
        return len(live_high)

    def reclaim(self, slot: EngineModelSlot) -> int:
        name = slot.spec.model_id
        if slot.scheduler.has_requests():
            raise ValueError(f"Coop slot {name!r} still has requests to drain")
        return self._release(slot)

    def _release(self, slot: EngineModelSlot) -> int:
        start = monotonic()
        name = slot.spec.model_id
        mem = self._memory(slot)
        mem.transition(SlotState.DRAINING)
        try:
            if slot.committed_block_gate is not None:
                slot.committed_block_gate.resize(0)
        except ValueError:
            mem.transition(SlotState.SERVING)
            raise
        self._worker.release_slot_cache(name)
        freed = self.ledger.release_slot(name)
        mem.transition(SlotState.IDLE_RECLAIMED)
        self.stats = replace(
            self.stats,
            reclaim_count=self.stats.reclaim_count + 1,
            total_reclaim_ms=self.stats.total_reclaim_ms + (monotonic() - start) * 1000,
            last_freed_bytes=freed,
        )
        return freed

    def shrink_active(
        self,
        slot: EngineModelSlot,
        *,
        allow_compact: bool = True,
        bytes_needed: int | None = None,
    ) -> int:
        """Non-destructively reclaim unused tail VMM granules from an active slot."""
        if not self._allow_active_shrink:
            return 0
        name = slot.spec.model_id
        worker_slot = self._worker.slots[name]
        mem = worker_slot.memory
        gate = slot.committed_block_gate
        cache = worker_slot.model_runner.extensible_kv_cache
        if mem.state is not SlotState.SERVING or gate is None or cache is None:
            return 0

        min_floor = self._min_protected_blocks(slot, cache)
        target = gate.reclaimable_tail_target(min_floor, self._active_headroom_blocks)
        plain_freed = max(0, cache.physical_bytes - cache.physical_bytes_for(target))
        need_more = bytes_needed is None or plain_freed < bytes_needed
        if allow_compact and self._allow_tail_compaction and need_more:
            pool = slot.scheduler.kv_cache_manager.block_pool
            live_count = sum(
                1 for blk in pool.blocks[1 : gate.committed_blocks] if blk.ref_cnt > 0
            )
            optimal_target = max(
                min_floor, 1 + live_count + self._active_headroom_blocks
            )
            if (
                cache.physical_bytes_for(optimal_target)
                < cache.physical_bytes_for(target)
                and self.compact_active_tail(slot) > 0
            ):
                target = gate.reclaimable_tail_target(
                    min_floor, self._active_headroom_blocks
                )
        if target >= gate.committed_blocks:
            return 0
        kept_bytes = cache.physical_bytes_for(target)
        if kept_bytes >= cache.physical_bytes:
            return 0
        # Keep every block that fits inside the retained granules at zero extra cost.
        target = min(gate.committed_blocks, cache.blocks_within(kept_bytes))
        if target >= gate.committed_blocks:
            return 0

        start = monotonic()
        old_blocks = gate.committed_blocks
        gate.resize(target)
        # Never re-open tail blocks if unmapping fails mid-way: partial driver
        # unmaps may already have invalidated tail addresses.
        freed = self._worker.shrink_vmm_cache(name, target)
        if freed == 0:
            gate.resize(old_blocks)
            return 0
        self.ledger.shrink_slot(name, freed)
        mem.last_rebalance_monotonic = monotonic()
        self.stats = replace(
            self.stats,
            active_shrink_count=self.stats.active_shrink_count + 1,
            total_active_shrink_ms=(
                self.stats.total_active_shrink_ms + (monotonic() - start) * 1000
            ),
            last_freed_bytes=freed,
        )
        return freed

    def extend(self, slot: EngineModelSlot, budget: int | None = None) -> int:
        """Commit free physical budget into a serving VMM slot in-place."""
        name = slot.spec.model_id
        mem = self._memory(slot)
        assert mem.state is SlotState.SERVING
        gate = slot.committed_block_gate
        assert gate is not None
        previous = mem.physical_cache_bytes
        maximum = previous + self.ledger.available_cache_bytes
        target_budget = maximum if budget is None else min(budget, maximum)
        blocks = self._worker.grow_vmm_cache(
            name, target_budget, self.ledger.device_limit_bytes
        )
        added = mem.physical_cache_bytes - previous
        if added > 0:
            self.ledger.grant_slot(name, added)
        if blocks > gate.committed_blocks:
            gate.resize(blocks)
            mem.last_rebalance_monotonic = monotonic()
        return max(added, 0)

    def offload_weights(self, slot: EngineModelSlot) -> int:
        """Offload an IDLE_RECLAIMED slot's device weights to host memory."""
        name = slot.spec.model_id
        mem = self._memory(slot)
        if mem.state is not SlotState.IDLE_RECLAIMED:
            raise ValueError(
                f"Coop slot {name!r} must be IDLE_RECLAIMED before weight offload"
            )
        if slot.scheduler.has_requests():
            raise ValueError(f"Coop slot {name!r} still has requests")
        start = monotonic()
        freed = self._worker.offload_slot_weights(name)
        self.ledger.release_weight_bytes(name, freed)
        mem.transition(SlotState.WEIGHTS_OFFLOADED)
        self.stats = replace(
            self.stats,
            weight_offload_count=self.stats.weight_offload_count + 1,
            total_weight_offload_ms=(
                self.stats.total_weight_offload_ms + (monotonic() - start) * 1000
            ),
            last_freed_bytes=freed,
        )
        return freed

    def rehydrate(
        self,
        slot: EngineModelSlot,
        budget: int | None = None,
        *,
        bump_generation: bool = True,
    ) -> None:
        start = monotonic()
        name = slot.spec.model_id
        mem = self._memory(slot)
        was_offloaded = mem.state is SlotState.WEIGHTS_OFFLOADED
        weight_bytes = mem.offloaded_weight_bytes if was_offloaded else 0
        if budget is None:
            budget = mem.initial_cache_bytes
        available = self.ledger.available_cache_bytes
        if budget + weight_bytes > available:
            raise ValueError(
                f"Coop slot {name!r} needs {budget + weight_bytes} bytes to wake, "
                f"but only {available} bytes are available"
            )
        mem.transition(SlotState.REHYDRATING)
        if bump_generation:
            slot.generation += 1
        limit = self.ledger.device_limit_bytes
        gate = slot.committed_block_gate
        weights_restored = not was_offloaded
        try:
            if was_offloaded:
                w_start = monotonic()
                self._worker.wake_slot_weights(name, limit)
                self.ledger.reserve_weight_bytes(name)
                weights_restored = True
                self.stats = replace(
                    self.stats,
                    weight_wake_count=self.stats.weight_wake_count + 1,
                    total_weight_wake_ms=(
                        self.stats.total_weight_wake_ms + (monotonic() - w_start) * 1000
                    ),
                )
            if gate is None:
                self._worker.rebuild_slot_cache(name, budget, limit)
                self._replace_scheduler(slot)
            else:
                blocks = self._worker.grow_vmm_cache(
                    name,
                    budget,
                    limit,
                    min_blocks=mem.min_committed_blocks,
                )
                gate.resize(blocks)
                if was_offloaded or mem.needs_graph_recapture:
                    self._worker.recapture_slot_graphs(name, limit)
        except BaseException:
            if mem.physical_cache_bytes:
                self._worker.release_slot_cache(name)
            mem.transition(
                SlotState.IDLE_RECLAIMED
                if weights_restored
                else SlotState.WEIGHTS_OFFLOADED
            )
            raise
        self.ledger.reserve_slot(name, mem.physical_cache_bytes)
        mem.transition(SlotState.SERVING)
        mem.idle_since_monotonic = None
        self.stats = replace(
            self.stats,
            rehydrate_count=self.stats.rehydrate_count + 1,
            total_rehydrate_ms=(
                self.stats.total_rehydrate_ms + (monotonic() - start) * 1000
            ),
        )

    def _make_room(
        self,
        slots: Mapping[str, EngineModelSlot],
        target: EngineModelSlot,
        bytes_needed: int,
        now: float,
        *,
        respect_idle_delay: bool = True,
        allow_partial: bool = False,
        in_flight_models: set[str] | None = None,
    ) -> list[tuple[EngineModelSlot, int]] | None:
        excluded = in_flight_models or set()
        remaining = bytes_needed - self.ledger.available_cache_bytes
        if remaining <= 0:
            return []

        idle_donors = sorted(
            (
                slot
                for slot in slots.values()
                if slot is not target
                and slot.spec.model_id not in excluded
                and self._memory(slot).state is SlotState.SERVING
                and self._memory(slot).physical_cache_bytes
                and not slot.scheduler.has_requests()
                and (
                    not respect_idle_delay
                    or (
                        self._memory(slot).idle_since_monotonic is not None
                        and now - (self._memory(slot).idle_since_monotonic or 0.0)
                        >= self._idle_seconds
                    )
                )
            ),
            key=lambda s: self._memory(s).physical_cache_bytes,
            reverse=True,
        )

        reclaimed_idle: list[tuple[EngineModelSlot, int]] = []
        reclaimed_ids: set[str] = set()
        for donor in idle_donors:
            freed = self.reclaim(donor)
            reclaimed_idle.append((donor, freed))
            reclaimed_ids.add(donor.spec.model_id)
            remaining -= freed
            if remaining <= 0:
                return reclaimed_idle

        offloaded_only: list[EngineModelSlot] = []
        if remaining > 0 and self._weight_elasticity == "sleep_cpu":
            weight_donors = sorted(
                (
                    slot
                    for slot in slots.values()
                    if slot is not target
                    and slot.spec.model_id not in excluded
                    and self._memory(slot).state is SlotState.IDLE_RECLAIMED
                    and not slot.scheduler.has_requests()
                ),
                key=lambda s: s.spec.model_id,
            )
            for donor in weight_donors:
                freed = self.offload_weights(donor)
                if donor.spec.model_id not in reclaimed_ids:
                    offloaded_only.append(donor)
                remaining -= freed
                if remaining <= 0:
                    return reclaimed_idle

        if remaining > 0 and self._allow_active_shrink:
            # Active VMM tail shrinking only touches ref_cnt==0 tail blocks and
            # synchronizes before unmapping, so in-flight and warm-idle peers stay safe;
            # live tail compaction runs only when the donor is not in-flight.
            active_donors = sorted(
                (
                    slot
                    for slot in slots.values()
                    if slot is not target
                    and self._memory(slot).state is SlotState.SERVING
                    and not slot.scheduler.waiting
                    and (
                        self._rebalance_cooldown_s <= 0.0
                        or (now - self._memory(slot).last_rebalance_monotonic)
                        >= self._rebalance_cooldown_s
                    )
                    and slot.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
                    > self._active_headroom_blocks
                ),
                key=lambda s: self._memory(s).physical_cache_bytes,
                reverse=True,
            )
            for donor in active_donors:
                freed = self.shrink_active(
                    donor,
                    allow_compact=donor.spec.model_id not in excluded,
                    bytes_needed=remaining,
                )
                remaining -= freed
                if remaining <= 0:
                    return reclaimed_idle

        if remaining > 0 and not allow_partial:
            for donor, freed in reclaimed_idle:
                self.rehydrate(donor, freed, bump_generation=False)
            for donor in offloaded_only:
                d_name = donor.spec.model_id
                d_mem = self._memory(donor)
                d_mem.transition(SlotState.REHYDRATING)
                try:
                    self._worker.wake_slot_weights(
                        d_name, self.ledger.device_limit_bytes
                    )
                    self.ledger.reserve_weight_bytes(d_name)
                except BaseException:
                    d_mem.transition(SlotState.WEIGHTS_OFFLOADED)
                    raise
                d_mem.transition(SlotState.IDLE_RECLAIMED)
            return None
        return reclaimed_idle

    def wake(
        self,
        slots: Mapping[str, EngineModelSlot],
        slot: EngineModelSlot,
        now: float,
        *,
        in_flight_models: set[str] | None = None,
    ) -> None:
        name = slot.spec.model_id
        mem = self._memory(slot)
        weight_bytes = (
            mem.offloaded_weight_bytes
            if mem.state is SlotState.WEIGHTS_OFFLOADED
            else 0
        )
        target = mem.initial_cache_bytes
        min_bytes = (
            self._worker.cache_bytes_for_blocks(name, mem.min_committed_blocks)
            if slot.committed_block_gate is not None
            else target
        )
        donors = self._make_room(
            slots,
            slot,
            target + weight_bytes,
            now,
            respect_idle_delay=False,
            allow_partial=True,
            in_flight_models=in_flight_models,
        )
        assert donors is not None
        available = self.ledger.available_cache_bytes
        if available < min_bytes + weight_bytes:
            for donor, freed in donors:
                self.rehydrate(donor, freed, bump_generation=False)
            raise ValueError(
                f"Coop slot {name!r} needs at least {min_bytes + weight_bytes} bytes "
                f"to wake, but only {available} bytes are available"
            )
        wake_budget = min(target, available - weight_bytes)
        try:
            self.rehydrate(slot, wake_budget)
        except (RuntimeError, ValueError):
            for donor, freed in donors:
                self.rehydrate(donor, freed, bump_generation=False)
            raise

    def maintain(
        self,
        slots: Mapping[str, EngineModelSlot],
        now: float,
        *,
        in_flight_models: set[str] | None = None,
    ) -> None:
        excluded = in_flight_models or set()
        for model_id, slot in slots.items():
            mem = self._memory(slot)
            if (
                mem.state not in (SlotState.SERVING, SlotState.IDLE_RECLAIMED)
                or slot.scheduler.has_requests()
                or model_id in excluded
            ):
                mem.idle_since_monotonic = None
            elif mem.idle_since_monotonic is None:
                mem.idle_since_monotonic = now

        if self._weight_elasticity == "sleep_cpu":
            for model_id, slot in slots.items():
                mem = self._memory(slot)
                if (
                    mem.state is SlotState.IDLE_RECLAIMED
                    and model_id not in excluded
                    and not slot.scheduler.has_requests()
                    and mem.idle_since_monotonic is not None
                    and (now - mem.idle_since_monotonic)
                    >= self._offload_weights_after_s
                ):
                    self.offload_weights(slot)

        for model_id, slot in slots.items():
            gate = slot.committed_block_gate
            if gate is None and model_id in excluded:
                continue
            mem = self._memory(slot)
            if mem.state is not SlotState.SERVING:
                continue
            shortfall = _block_shortfall(slot, self._active_headroom_blocks)
            if shortfall <= 0:
                continue
            scheduler = slot.scheduler
            if gate is None and (scheduler.running or scheduler.finished_req_ids):
                continue
            blocks = (
                gate.committed_blocks
                if gate is not None
                else scheduler.kv_cache_manager.block_pool.num_gpu_blocks
            )
            desired = min(
                self._worker.cache_bytes_for_blocks(model_id, blocks + shortfall),
                self.ledger.cache_budget,
            )
            previous = mem.physical_cache_bytes
            if desired <= previous:
                if gate is not None:
                    self.extend(slot, previous)
                continue
            donors = self._make_room(
                slots,
                slot,
                desired - previous,
                now,
                respect_idle_delay=True,
                allow_partial=gate is not None,
                in_flight_models=excluded,
            )
            if donors is None or self.ledger.available_cache_bytes <= 0:
                continue
            if gate is not None:
                self.extend(slot, desired)
            else:
                waiting = list(scheduler.waiting)
                self._release(slot)
                try:
                    self.rehydrate(
                        slot,
                        self.ledger.available_cache_bytes,
                        bump_generation=False,
                    )
                except (RuntimeError, ValueError):
                    self.rehydrate(slot, previous, bump_generation=False)
                    for req in waiting:
                        slot.scheduler.add_request(req)
                    raise
                for req in waiting:
                    slot.scheduler.add_request(req)
