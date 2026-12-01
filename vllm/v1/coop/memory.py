# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from vllm.v1.coop.slot import CacheBackend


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
    total_reclaim_ms: float = 0.0
    total_rehydrate_ms: float = 0.0
    total_active_shrink_ms: float = 0.0
    last_freed_bytes: int = 0
