# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    import torch

    from vllm.v1.coop.config import SlotSpec
    from vllm.v1.coop.kv_cache import CommittedBlockGate
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

CacheBackend = Literal["static", "vmm", "rebuild"]


class SlotState(Enum):
    """Memory residency lifecycle for a model slot's KV cache and weights."""

    SERVING = auto()
    DRAINING = auto()
    IDLE_RECLAIMED = auto()
    WEIGHTS_OFFLOADED = auto()
    REHYDRATING = auto()


_VALID_TRANSITIONS: dict[SlotState, frozenset[SlotState]] = {
    SlotState.SERVING: frozenset({SlotState.DRAINING}),
    SlotState.DRAINING: frozenset({SlotState.IDLE_RECLAIMED, SlotState.SERVING}),
    SlotState.IDLE_RECLAIMED: frozenset(
        {SlotState.REHYDRATING, SlotState.WEIGHTS_OFFLOADED}
    ),
    SlotState.WEIGHTS_OFFLOADED: frozenset({SlotState.REHYDRATING}),
    SlotState.REHYDRATING: frozenset(
        {SlotState.SERVING, SlotState.IDLE_RECLAIMED, SlotState.WEIGHTS_OFFLOADED}
    ),
}


@dataclass
class SlotMemory:
    """Physical and reserved KV memory state owned by a worker slot."""

    state: SlotState = SlotState.SERVING
    backend: CacheBackend = "static"
    physical_cache_bytes: int = 0
    initial_cache_bytes: int = 0
    reserved_cache_bytes: int = 0
    min_committed_blocks: int = 0
    idle_since_monotonic: float | None = None
    offloaded_weight_bytes: int = 0
    needs_graph_recapture: bool = False
    last_rebalance_monotonic: float = 0.0

    def transition(self, target: SlotState) -> None:
        if target not in _VALID_TRANSITIONS[self.state]:
            raise ValueError(
                f"Invalid Coop slot state transition {self.state.name} -> {target.name}"
            )
        self.state = target


@dataclass
class WorkerModelSlot:
    """Worker-owned runner, workspace lane, and planned cache configurations."""

    spec: "SlotSpec"
    lane_id: int
    model_runner: "GPUModelRunner"
    compute_stream: "torch.Stream | None" = None
    graph_pool: tuple[int, int] | None = None
    kv_cache_config: "KVCacheConfig | None" = None
    scheduler_kv_cache_config: "KVCacheConfig | None" = None
    graph_captured: bool = False
    has_piecewise_graphs: bool = False
    graph_capture_seconds: float = 0.0
    graph_capture_bytes: int = 0
    captured_decode_max_reqs: int = 0
    last_step_end_event: "torch.Event | None" = None
    memory: SlotMemory = field(default_factory=SlotMemory)


@dataclass
class EngineModelSlot:
    """Engine-owned scheduler, committed-block gate, and request namespace."""

    spec: "SlotSpec"
    scheduler: "Scheduler"
    generation: int = 0
    committed_block_gate: "CommittedBlockGate | None" = None
    structured_output_manager: "StructuredOutputManager | None" = None
    block_hasher: Callable[[Any], list[Any]] | None = None


@dataclass(frozen=True)
class RequestHandle:
    """Identifies one admission of an external request within a slot."""

    model_id: str
    slot_generation: int
    external_request_id: str
    internal_request_id: str


class RequestRegistry:
    """Active request identities, updated by the engine owner thread."""

    def __init__(self) -> None:
        self._active_keys: set[tuple[str, int, str]] = set()
        self._requests: dict[str, RequestHandle] = {}

    def register(
        self, model_id: str, slot_generation: int, external_request_id: str
    ) -> RequestHandle:
        key = (model_id, slot_generation, external_request_id)
        if key in self._active_keys:
            raise ValueError(
                f"Request {external_request_id!r} is already active in "
                f"slot {model_id!r}"
            )

        handle = RequestHandle(*key, uuid4().hex)
        self._active_keys.add(key)
        self._requests[handle.internal_request_id] = handle
        return handle

    def get(self, internal_request_id: str) -> RequestHandle | None:
        return self._requests.get(internal_request_id)

    def remove(self, internal_request_id: str) -> RequestHandle | None:
        handle = self._requests.pop(internal_request_id, None)
        if handle is not None:
            self._active_keys.remove(
                (handle.model_id, handle.slot_generation, handle.external_request_id)
            )
        return handle

    def clear(self) -> None:
        self._requests.clear()
        self._active_keys.clear()
