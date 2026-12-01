# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import ceil
from time import monotonic
from types import MappingProxyType
from typing import TYPE_CHECKING

from vllm.v1.coop.slot import CacheBackend, EngineModelSlot, SlotState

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
    ) -> None:
        assert worker.ledger is not None
        self.ledger = worker.ledger
        self._worker = worker
        self._replace_scheduler = replace_scheduler
        self._idle_seconds = idle_after_ms / 1000
        self._active_headroom_blocks = active_headroom_blocks
        backend = next(iter(worker.slots.values())).memory.backend
        self._allow_active_shrink = allow_active_shrink and backend == "vmm"
        self.stats = ElasticStats(backend)

    def _memory(self, slot: EngineModelSlot):
        return self._worker.slots[slot.spec.model_id].memory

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

    def shrink_active(self, slot: EngineModelSlot) -> int:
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

        target = gate.reclaimable_tail_target(
            cache.min_committed_blocks, self._active_headroom_blocks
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
        if added <= 0:
            return 0
        self.ledger.grant_slot(name, added)
        gate.resize(blocks)
        return added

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
        if budget is None:
            budget = mem.initial_cache_bytes
        available = self.ledger.available_cache_bytes
        if budget > available:
            raise ValueError(
                f"Coop slot {name!r} needs {budget} cache bytes to wake, "
                f"but only {available} bytes are available"
            )
        mem.transition(SlotState.REHYDRATING)
        if bump_generation:
            slot.generation += 1
        limit = self.ledger.device_limit_bytes
        gate = slot.committed_block_gate
        try:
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
        except BaseException:
            if mem.physical_cache_bytes:
                self._worker.release_slot_cache(name)
            mem.transition(SlotState.IDLE_RECLAIMED)
            raise
        self.ledger.reserve_slot(name, mem.physical_cache_bytes)
        mem.transition(SlotState.SERVING)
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
        for donor in idle_donors:
            freed = self.reclaim(donor)
            reclaimed_idle.append((donor, freed))
            remaining -= freed
            if remaining <= 0:
                return reclaimed_idle

        if remaining > 0 and self._allow_active_shrink:
            # Active VMM tail shrinking only touches ref_cnt==0 tail blocks and
            # synchronizes before unmapping, so in-flight and warm-idle peers stay safe.
            active_donors = sorted(
                (
                    slot
                    for slot in slots.values()
                    if slot is not target
                    and self._memory(slot).state is SlotState.SERVING
                    and not slot.scheduler.waiting
                    and slot.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
                    > self._active_headroom_blocks
                ),
                key=lambda s: self._memory(s).physical_cache_bytes,
                reverse=True,
            )
            for donor in active_donors:
                freed = self.shrink_active(donor)
                remaining -= freed
                if remaining <= 0:
                    return reclaimed_idle

        if remaining > 0 and not allow_partial:
            for donor, freed in reclaimed_idle:
                self.rehydrate(donor, freed, bump_generation=False)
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
        target = mem.initial_cache_bytes
        min_bytes = (
            self._worker.cache_bytes_for_blocks(name, mem.min_committed_blocks)
            if slot.committed_block_gate is not None
            else target
        )
        donors = self._make_room(
            slots,
            slot,
            target,
            now,
            respect_idle_delay=False,
            allow_partial=True,
            in_flight_models=in_flight_models,
        )
        assert donors is not None
        available = self.ledger.available_cache_bytes
        if available < min_bytes:
            for donor, freed in donors:
                self.rehydrate(donor, freed, bump_generation=False)
            raise ValueError(
                f"Coop slot {name!r} needs at least {min_bytes} cache bytes "
                f"to wake, but only {available} bytes are available"
            )
        wake_budget = min(target, available)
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
                mem.state is not SlotState.SERVING
                or slot.scheduler.has_requests()
                or model_id in excluded
            ):
                mem.idle_since_monotonic = None
            elif mem.idle_since_monotonic is None:
                mem.idle_since_monotonic = now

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
