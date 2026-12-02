# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from queue import Empty, Queue
from threading import Event, Lock, Thread, get_ident
from time import monotonic, sleep
from traceback import clear_frames
from typing import Any

from msgspec.structs import replace

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams, SamplingType
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.kv_cache import CommittedBlockGate
from vllm.v1.coop.memory import (
    ElasticStats,
    MemoryLedgerSnapshot,
    VMMKVPoolController,
)
from vllm.v1.coop.slot import (
    EngineModelSlot,
    RequestHandle,
    RequestRegistry,
    SlotState,
    WorkerModelSlot,
)
from vllm.v1.coop.telemetry import SpatialStats, StepTelemetry
from vllm.v1.coop.worker import CoopMultiModelWorker, use_slot_context
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.sample.logit_bias import (
    MAX_NUM_ALLOWED_TOKEN_IDS,
    MAX_NUM_LOGIT_BIAS_TOKENS,
    MAX_NUM_STOP_TOKEN_IDS,
)

logger = init_logger(__name__)


def _validate_sampler_limits(params: SamplingParams, prompt_len: int) -> None:
    # MRV2 stages the seed as int64 and the minimum sequence length as int32.
    if params.seed is not None and not -(1 << 63) <= params.seed < (1 << 63):
        raise VLLMValidationError("seed must fit in int64", parameter="seed")
    if prompt_len + params.min_tokens >= (1 << 31):
        raise VLLMValidationError(
            "prompt length plus min_tokens must fit in int32", parameter="min_tokens"
        )

    sizes = (
        (
            "allowed_token_ids",
            len(params.allowed_token_ids or ()),
            MAX_NUM_ALLOWED_TOKEN_IDS,
        ),
        ("logit_bias", len(params.logit_bias or ()), MAX_NUM_LOGIT_BIAS_TOKENS),
        (
            "stop_token_ids",
            len(params.all_stop_token_ids) if params.min_tokens else 0,
            MAX_NUM_STOP_TOKEN_IDS,
        ),
    )
    for parameter, size, limit in sizes:
        if size > limit:
            raise VLLMValidationError(
                f"{parameter} has {size} entries, exceeding the Runner limit {limit}",
                parameter=parameter,
            )


@dataclass(frozen=True)
class CoopRequestOutput:
    handle: RequestHandle
    output: EngineCoreOutput


@dataclass(frozen=True)
class CoopStepResult:
    model_id: str | None
    num_scheduled_tokens: int
    num_cleaned_requests: int
    outputs: list[CoopRequestOutput]


_DEFAULT_DECODE_EWMA_MS = 25.0
_DEFAULT_PREFILL_EWMA_MS = 250.0
_EWMA_ALPHA = 0.25


class _SlotCompletionWaiter:
    """Dedicated waiter thread per slot using blocking GPU event sync.

    Calls `copy_event.synchronize()` in C++ (releasing the GIL, 0% CPU) and
    notifies the owner thread immediately via `ready_queue` + `wakeup`.
    One thread per slot guarantees strict FIFO ordering within a slot while
    allowing out-of-order notifications across slots.
    """

    def __init__(
        self,
        model_id: str,
        ready_queue: Queue[tuple[str, int]],
        wakeup: Event,
    ) -> None:
        self._model_id = model_id
        self._ready_queue = ready_queue
        self._wakeup = wakeup
        self._in_queue: Queue[tuple[int, Any] | None] = Queue()
        self._thread = Thread(
            target=self._run,
            name=f"coop-waiter-{model_id}",
            daemon=True,
        )
        self._thread.start()

    def set_wakeup(self, wakeup: Event) -> None:
        self._wakeup = wakeup

    def submit(self, launch_order: int, event: Any) -> None:
        self._in_queue.put((launch_order, event))

    def _run(self) -> None:
        while (item := self._in_queue.get()) is not None:
            launch_order, event = item
            try:
                if event is not None:
                    event.synchronize()
            except Exception:
                # Surface any GPU error when the owner calls get_output().
                pass
            self._ready_queue.put((self._model_id, launch_order))
            self._wakeup.set()

    def close(self) -> None:
        self._in_queue.put(None)
        self._thread.join(timeout=5.0)


@dataclass(frozen=True)
class _PendingSlotStep:
    model_id: str
    slot: EngineModelSlot
    scheduled: SchedulerOutput
    raw_output: ModelRunnerOutput | AsyncModelRunnerOutput
    cleaned_count: int
    launch_order: int = 0
    is_prefill: bool = False
    uses_graph: bool = False
    has_waiter: bool = False

    def is_ready(self) -> bool:
        raw = self.raw_output
        if isinstance(raw, AsyncModelRunnerOutput):
            event = getattr(raw, "copy_event", None)
            return bool(event.query()) if event is not None else False
        return True


def _min_atomic_schedule_tokens(scheduler: Scheduler) -> int:
    """Return minimum token budget so unchunked MM items can schedule in one pass."""
    decoding_reqs = sum(
        1
        for req in scheduler.running
        if req.num_computed_tokens >= req.num_prompt_tokens
    )
    if not scheduler.scheduler_config.disable_chunked_mm_input:
        return max(1, decoding_reqs)
    prefill_reqs = [
        req
        for req in scheduler.running
        if req.num_computed_tokens < req.num_prompt_tokens
    ]
    if scheduler.waiting:
        prefill_reqs.append(scheduler.waiting.peek_request())
    min_prefill = 1
    for req in prefill_reqs:
        if not req.mm_features:
            continue
        computed = req.num_computed_tokens
        for feat in req.mm_features:
            end = feat.mm_position.offset + feat.mm_position.length
            if end <= computed:
                continue
            min_prefill = max(min_prefill, end - computed)
            break
    return min_prefill + decoding_reqs


def _slot_next_is_prefill(slot: EngineModelSlot) -> bool:
    """Estimate whether the slot's next scheduled step will run prefill."""
    scheduler = slot.scheduler
    if (
        scheduler.waiting
        and len(scheduler.running) < scheduler.max_num_running_reqs
    ):
        return True
    return any(
        req.num_computed_tokens < req.num_prompt_tokens for req in scheduler.running
    )


def _step_may_replay_graph(
    scheduler: Scheduler,
    worker_slot: WorkerModelSlot,
    scheduled: SchedulerOutput,
) -> bool:
    """Mirror native decode_graph_eligible conservatively for shared-pool safety."""
    if not worker_slot.graph_captured or not scheduled.total_num_scheduled_tokens:
        return False
    if worker_slot.has_piecewise_graphs:
        return True
    if len(scheduled.num_scheduled_tokens) > worker_slot.captured_decode_max_reqs:
        return False
    for req_id, tokens in scheduled.num_scheduled_tokens.items():
        req = scheduler.requests.get(req_id)
        if req is None:
            return True
        prior_computed = req.num_computed_tokens - tokens
        # Native runner treats both decode and 1-token prompt continuations as
        # decode-graph eligible (see GPUModelRunner._prepare_inputs).
        is_decode = prior_computed >= req.num_prompt_tokens
        is_one_token_ext = tokens == 1 and prior_computed > 0
        if not (is_decode or is_one_token_ext):
            return False
    return True


def _count_decode_and_prefill(
    scheduler: Scheduler, scheduled: SchedulerOutput
) -> tuple[int, int]:
    num_decode_reqs = 0
    num_prefill_tokens = 0
    for req_id, tokens in scheduled.num_scheduled_tokens.items():
        req = scheduler.requests.get(req_id)
        if (
            req is not None
            and req.num_computed_tokens - tokens >= req.num_prompt_tokens
        ):
            num_decode_reqs += 1
        else:
            num_prefill_tokens += tokens
    return num_decode_reqs, num_prefill_tokens


class CoopEngineCore:
    """Run native scheduler steps across single-GPU model slots."""

    def __init__(self, config: CoopConfig) -> None:
        self._owner_thread = get_ident()
        self._cancel_lock = Lock()
        self._requests = RequestRegistry()
        self._pending_cancellations: set[str] = set()
        self._cleanup = ExitStack()
        self._closed = False
        self._failed = False
        self.slots: dict[str, EngineModelSlot] = {}
        self._slot_order = tuple(slot.model_id for slot in config.slots)
        self._next_slot_index = 0
        self._scheduling_policy = config.scheduling_policy
        self._graph_pool_mode = config.graph_pool_mode
        self._peer_aware_chunk_tokens = config.peer_aware_chunk_tokens
        self._enable_step_telemetry = (
            config.enable_step_telemetry or config.scheduling_policy == "gpu_time_drr"
        )
        self._last_maintain_monotonic = 0.0
        self._maintain_dirty = True
        # Match startup memory ledger's top-K transient activation peak budget:
        # at most K independent GPU slots execute concurrently at once.
        max_k = config.max_concurrent_slots or 2
        self._pipeline_depth = (
            min(len(self._slot_order), max_k)
            if config.async_pipeline and len(self._slot_order) > 1
            else 1
        )
        self._max_concurrent_prefills = config.max_concurrent_prefills
        self._active_headroom_blocks = config.active_shrink_headroom_blocks
        # When async_pipeline=False with multiple slots (_pipeline_depth=1),
        # keep per-slot depth at 1 so one slot cannot monopolize the single slot
        # quota and starve peer slots under AsyncScheduler.
        allow_depth2 = config.async_pipeline or len(self._slot_order) == 1
        self._slot_max_depth: dict[str, int] = {
            slot.model_id: (
                2
                if allow_depth2 and slot.vllm_config.scheduler_config.async_scheduling
                else 1
            )
            for slot in config.slots
        }
        self._slot_queues: dict[str, deque[_PendingSlotStep]] = {
            mid: deque() for mid in self._slot_order
        }
        self._in_flight_models: set[str] = set()
        self._pending_aborts: dict[str, list[str]] = defaultdict(list)
        self._ready_queue: Queue[tuple[str, int]] = Queue()
        self._ready_orders: set[int] = set()
        self._wakeup: Event = Event()
        self._waiters: dict[str, _SlotCompletionWaiter] = {}
        self._next_step_id = 0
        self._next_launch_order = 0
        self._overlapped_steps = 0
        self._serialized_steps = 0
        self._out_of_order_completions = 0
        self._prefix_hash_initialized = False
        self._ewma_decode_ms: dict[str, float] = {
            mid: _DEFAULT_DECODE_EWMA_MS for mid in self._slot_order
        }
        self._ewma_prefill_ms: dict[str, float] = {
            mid: _DEFAULT_PREFILL_EWMA_MS for mid in self._slot_order
        }
        self._deficit_ms: dict[str, float] = {mid: 0.0 for mid in self._slot_order}
        self._memory_controller: VMMKVPoolController | None = None
        try:
            self._worker = CoopMultiModelWorker(config)
            # ExitStack runs callbacks LIFO: register _worker.close first so
            # _close_waiters and _shutdown_schedulers finish BEFORE GPU teardown.
            self._cleanup.callback(self._worker.close)
            self._cleanup.callback(self.slots.clear)
            self._cleanup.callback(self._shutdown_schedulers)
            # On ROCm multi-stream spatial mode, concurrent hipEventSynchronize
            # calls from background waiter threads contend on rocclr's internal
            # queue/host-wait lock and serialize independent streams. Use
            # non-blocking event.query() polling in that mode instead.
            use_waiter_threads = not (
                current_platform.is_rocm()
                and config.spatial_mode != "off"
                and len(self._slot_order) > 1
            )
            for worker_slot in self._worker.slots.values():
                scheduler, gate, manager, block_hasher = self._build_scheduler(
                    worker_slot
                )
                mid = worker_slot.spec.model_id
                self.slots[mid] = EngineModelSlot(
                    worker_slot.spec,
                    scheduler,
                    committed_block_gate=gate,
                    structured_output_manager=manager,
                    block_hasher=block_hasher,
                )
                if use_waiter_threads:
                    self._waiters[mid] = _SlotCompletionWaiter(
                        mid, self._ready_queue, self._wakeup
                    )
            self._cleanup.callback(self._close_waiters)
            if config.elastic_mode != "static":
                self._memory_controller = VMMKVPoolController(
                    self._worker,
                    self._replace_scheduler,
                    allow_active_shrink=config.elastic_mode == "shared_vmm",
                    idle_after_ms=config.reclaim_idle_after_ms,
                    active_headroom_blocks=config.active_shrink_headroom_blocks,
                    rebalance_cooldown_ms=config.vmm_rebalance_cooldown_ms,
                    allow_tail_compaction=config.vmm_tail_compaction,
                    weight_elasticity=config.weight_elasticity,
                    offload_weights_after_ms=config.offload_weights_after_ms,
                )
            # Freeze resident model/framework objects to avoid Gen-2 GC STW
            # pauses during steady-state multi-model serving (matches EngineCore).
            gc.collect()
            gc.freeze()
            self._cleanup.callback(gc.unfreeze)
        except BaseException as error:
            self._fail(error)
            raise

    def _build_scheduler(
        self, worker_slot: WorkerModelSlot
    ) -> tuple[Scheduler, CommittedBlockGate | None, StructuredOutputManager, Any]:
        spec = worker_slot.spec
        cfg = spec.vllm_config
        cache = worker_slot.scheduler_kv_cache_config
        assert cache is not None
        with use_slot_context(spec, worker_slot.lane_id):
            if not cache.kv_cache_groups:
                cfg.scheduler_config.enable_chunked_prefill = False
            manager = StructuredOutputManager(cfg)
            block_size, hash_block_size = resolve_kv_cache_block_sizes(cache, cfg)
            block_hasher = None
            if cfg.cache_config.enable_prefix_caching:
                hash_fn = get_hash_fn_by_name(cfg.cache_config.prefix_caching_hash_algo)
                if not self._prefix_hash_initialized:
                    init_none_hash(hash_fn)
                    self._prefix_hash_initialized = True
                block_hasher = get_request_block_hasher(
                    hash_block_size, hash_fn, cfg.num_hash_lookahead_tokens
                )
            scheduler_cls = cfg.scheduler_config.get_scheduler_cls()
            scheduler = scheduler_cls(
                cfg,
                cache,
                manager,
                block_size=block_size,
                hash_block_size=hash_block_size,
            )
            gate: CommittedBlockGate | None = None
            extensible = worker_slot.model_runner.extensible_kv_cache
            if extensible is not None:
                gate = CommittedBlockGate(
                    scheduler.kv_cache_manager.block_pool,
                    extensible.num_committed_blocks,
                )
        return scheduler, gate, manager, block_hasher

    def _replace_scheduler(self, slot: EngineModelSlot) -> None:
        slot.scheduler.shutdown()
        if slot.structured_output_manager is not None:
            slot.structured_output_manager.clear_backend()
        worker_slot = self._worker.slots[slot.spec.model_id]
        (
            slot.scheduler,
            slot.committed_block_gate,
            slot.structured_output_manager,
            slot.block_hasher,
        ) = self._build_scheduler(worker_slot)

    def _close_waiters(self) -> None:
        for waiter in self._waiters.values():
            waiter.close()
        self._waiters.clear()

    def set_wakeup_event(self, wakeup: Event) -> None:
        """Bind an external owner wakeup event to all completion waiters."""
        self._wakeup = wakeup
        for waiter in self._waiters.values():
            waiter.set_wakeup(wakeup)

    def _shutdown_schedulers(self) -> None:
        for slot in self.slots.values():
            slot.scheduler.shutdown()
            if slot.structured_output_manager is not None:
                slot.structured_output_manager.clear_backend()

    def check_admission(self, model_id: str) -> EngineModelSlot:
        """Check a slot's capacity before preparing a request."""
        self.check_running()
        slot = self.slots[model_id]
        if slot.scheduler.get_num_unfinished_requests() >= slot.spec.max_queued_reqs:
            raise ValueError(f"Coop slot {model_id!r} has reached max_queued_reqs")
        return slot

    def add_request(self, model_id: str, request: EngineCoreRequest) -> RequestHandle:
        """Admit a preprocessed text request with an external request ID."""
        slot = self.check_admission(model_id)
        scheduler = slot.scheduler
        params = request.sampling_params
        if (
            params is None
            or params.n != 1
            or params.max_tokens is None
            or request.pooling_params is not None
            or request.lora_request is not None
            or request.prompt_embeds is not None
            or request.resumable
            or request.abort_immediately
        ):
            raise ValueError("Coop requires a single generation request")
        if request.mm_features and any(
            feat.data is None for feat in request.mm_features
        ):
            raise ValueError("Coop requires complete multimodal feature data")
        if params.structured_outputs is not None:
            raise ValueError("Coop does not support structured outputs")
        if params.sampling_type == SamplingType.RANDOM:
            raise ValueError("Coop requires an explicit seed for random sampling")
        tokens = request.prompt_token_ids
        if tokens is None or not 0 < len(tokens) < scheduler.max_model_len:
            raise ValueError(
                "Coop prompt must leave room for at least one output token"
            )
        if (
            not scheduler.scheduler_config.enable_chunked_prefill
            and len(tokens) > scheduler.max_num_scheduled_tokens
        ):
            raise ValueError(
                f"Coop slot {model_id!r} has chunked prefill disabled and the "
                f"{len(tokens)}-token prompt exceeds max_num_scheduled_tokens "
                f"({scheduler.max_num_scheduled_tokens})"
            )
        _validate_sampler_limits(params, len(tokens))

        if self._memory_controller is not None and self._worker.slots[
            model_id
        ].memory.state in (SlotState.IDLE_RECLAIMED, SlotState.WEIGHTS_OFFLOADED):
            try:
                self._memory_controller.wake(
                    self.slots,
                    slot,
                    monotonic(),
                    in_flight_models=self._in_flight_models,
                )
            except ValueError:
                raise
            except BaseException as error:
                self._fail(error)
                raise
            scheduler = slot.scheduler

        external_id = request.request_id
        if request.external_req_id is not None:
            external_id = request.external_req_id
        with self._cancel_lock:
            handle = self._requests.register(model_id, slot.generation, external_id)
        try:
            native_request = Request.from_engine_core_request(
                replace(request, request_id=handle.internal_request_id),
                block_hasher=slot.block_hasher,
            )
        except BaseException:
            self._retire(handle.internal_request_id)
            raise
        try:
            scheduler.add_request(native_request)
        except BaseException as error:
            self._fail(error)
            raise
        self._maintain_dirty = True
        return handle

    def _flush_pending_aborts(self, model_id: str) -> None:
        pending = self._pending_aborts.pop(model_id, None)
        if not pending:
            return
        for request in self.slots[model_id].scheduler.finish_requests(
            pending, RequestStatus.FINISHED_ABORTED
        ):
            self._retire(request.request_id)
        self._maintain_dirty = True

    def abort_requests(self, model_id: str, internal_ids: list[str]) -> None:
        """Clean up requests whose outputs have already been finalized.

        If the slot already has a subsequent step in flight (e.g. refill-first
        or AsyncScheduler), defer the abort until the next safe scheduler point.
        """
        self.check_running()
        if not internal_ids:
            return
        if model_id in self._in_flight_models:
            self._pending_aborts[model_id].extend(internal_ids)
            return
        for request in self.slots[model_id].scheduler.finish_requests(
            internal_ids, RequestStatus.FINISHED_ABORTED
        ):
            self._retire(request.request_id)
        self._maintain_dirty = True

    def cancel(self, handle: RequestHandle) -> bool:
        """Queue cancellation of a live admission. May be called from any thread."""
        internal_id = handle.internal_request_id
        with self._cancel_lock:
            if self._requests.get(internal_id) != handle:
                return False
            self._pending_cancellations.add(internal_id)
            return True

    def _update_step_ewmas(self) -> None:
        if not self._enable_step_telemetry:
            return
        for item in self._worker.step_timer.poll_completed_gpu_ms():
            if item.gpu_ms is None or item.num_scheduled_tokens <= 0:
                continue
            table = (
                self._ewma_prefill_ms
                if item.num_prefill_tokens > 0
                else self._ewma_decode_ms
            )
            prev = table.get(item.model_id)
            if prev is None:
                table[item.model_id] = item.gpu_ms
            else:
                table[item.model_id] = (
                    _EWMA_ALPHA * item.gpu_ms + (1.0 - _EWMA_ALPHA) * prev
                )

    def _maybe_maintain(self, *, force: bool = False) -> None:
        if self._memory_controller is None:
            return
        # Fast O(1) low-water check so steady-state decode under working_set
        # triggers on-demand VMM growth before hitting scheduler preemption.
        low_water = any(
            s.committed_block_gate is not None
            and (s.scheduler.running or s.scheduler.waiting)
            and s.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
            <= self._active_headroom_blocks
            for s in self.slots.values()
        )
        now = monotonic()
        if (
            not force
            and not low_water
            and not self._maintain_dirty
            and (now - self._last_maintain_monotonic) < 0.05
        ):
            return
        self._maintain_dirty = False
        self._last_maintain_monotonic = now
        self._memory_controller.maintain(
            self.slots,
            now,
            in_flight_models=self._in_flight_models,
        )

    def drain_telemetry(self, *, wait: bool = False) -> list[StepTelemetry]:
        """Return completed GPU step timings in submission order."""
        self.check_running()
        self._update_step_ewmas()
        return self._worker.step_timer.harvest_ready(wait=wait)

    def _queue_heads(self) -> list[_PendingSlotStep]:
        return [q[0] for q in self._slot_queues.values() if q]

    def _all_in_flight(self) -> list[_PendingSlotStep]:
        return [p for q in self._slot_queues.values() for p in q]

    def _pop_queue_head(self, pending: _PendingSlotStep) -> None:
        q = self._slot_queues[pending.model_id]
        assert q and q[0] is pending
        q.popleft()
        if not q:
            self._in_flight_models.discard(pending.model_id)
        self._ready_orders.discard(pending.launch_order)

    def has_event_waiters_for_all_in_flight(self) -> bool:
        """Return whether every currently in-flight queue head has a waiter."""
        heads = self._queue_heads()
        return bool(heads) and all(p.has_waiter for p in heads)

    def has_unfinished_requests(self) -> bool:
        """Return whether any slot has queued, running, or in-flight work."""
        self.check_running()
        return bool(self._in_flight_models) or any(
            slot.scheduler.has_requests() for slot in self.slots.values()
        )

    def memory_ledger(self) -> MemoryLedgerSnapshot:
        """Return the current KV cache budget and per-slot physical charges."""
        self.check_running()
        assert self._worker.ledger is not None
        return self._worker.ledger.snapshot(self._worker.device_memory())

    def elastic_stats(self) -> ElasticStats:
        """Return completed elastic cache maintenance statistics."""
        self.check_running()
        if self._memory_controller is None:
            return ElasticStats("static")
        return self._memory_controller.stats

    def spatial_stats(self) -> SpatialStats:
        """Return profiling-gated spatial co-execution state and counters."""
        self.check_running()
        return dataclass_replace(
            self._worker.spatial_stats,
            overlapped_steps=self._overlapped_steps,
            serialized_steps=self._serialized_steps,
            out_of_order_completions=self._out_of_order_completions,
        )

    def maintain_idle(self) -> None:
        """Advance elastic idle maintenance even when no requests are active."""
        self.check_running()
        if self._memory_controller is not None:
            self._memory_controller.maintain(
                self.slots,
                monotonic(),
                in_flight_models=self._in_flight_models,
            )

    def step(self) -> CoopStepResult:
        """Advance runnable slots and finalize the first ready step."""
        self.check_running()
        try:
            self._update_step_ewmas()
            outputs = self._apply_cancellations(exclude_models=self._in_flight_models)
            if outputs:
                self._maintain_dirty = True
            self._maybe_maintain(force=True)
            self._fill_pipeline()
            if not self._in_flight_models:
                return CoopStepResult(None, 0, 0, outputs)
            pending = self._pop_ready_or_wait()
            return self._finalize_step(pending, outputs)
        except BaseException as error:
            self._fail(error)
            raise

    def poll_step(self) -> CoopStepResult:
        """Advance runnable slots and finalize one ready step without blocking."""
        results = self.poll_steps(max_harvest=1)
        if not results:
            return CoopStepResult(None, 0, 0, [])
        return results[0]

    def poll_steps(self, *, max_harvest: int | None = None) -> list[CoopStepResult]:
        """Advance runnable slots, harvest ready steps, and immediately refill."""
        self.check_running()
        try:
            self._update_step_ewmas()
            outputs = self._apply_cancellations(exclude_models=self._in_flight_models)
            if outputs:
                self._maintain_dirty = True
            self._maybe_maintain()
            self._fill_pipeline()
            results: list[CoopStepResult] = []
            while max_harvest is None or len(results) < max_harvest:
                pending = self._find_ready()
                if pending is None:
                    break
                heads = self._queue_heads()
                oldest_order = min(p.launch_order for p in heads)
                if pending.launch_order > oldest_order:
                    self._out_of_order_completions += 1
                self._pop_queue_head(pending)
                step_outputs = outputs if not results else []
                results.append(self._finalize_step(pending, step_outputs))
            if results:
                # Refill-first: immediately launch the next GPU step for freed
                # slot(s) before returning outputs for CPU detokenization/SSE.
                self._maybe_maintain()
                self._fill_pipeline()
            elif outputs:
                results.append(CoopStepResult(None, 0, 0, outputs))
            return results
        except BaseException as error:
            self._fail(error)
            raise

    def _runnable_slots(
        self, stalled: set[str] | None = None
    ) -> list[EngineModelSlot]:
        ordered: list[EngineModelSlot] = []
        n = len(self._slot_order)
        active_slots = len(self._in_flight_models)
        # When N > _pipeline_depth and an idle runnable slot is waiting for a
        # concurrency slot, let active slots drain from depth=1 -> 0 instead of
        # indefinitely refilling to depth=2 and starving waiting peers.
        has_waiting_idle_slot = (
            n > self._pipeline_depth
            and active_slots >= self._pipeline_depth
            and any(
                not self._slot_queues[mid]
                and (not stalled or mid not in stalled)
                and self.slots[mid].scheduler.has_requests()
                and self.slots[mid].scheduler.should_schedule()
                for mid in self._slot_order
            )
        )
        in_flight_prefills = (
            len({p.model_id for p in self._all_in_flight() if p.is_prefill})
            if self._max_concurrent_prefills is not None
            else 0
        )
        for offset in range(n):
            model_id = self._slot_order[(self._next_slot_index + offset) % n]
            if stalled and model_id in stalled:
                continue
            q = self._slot_queues[model_id]
            if len(q) >= self._slot_max_depth[model_id]:
                continue
            if q and has_waiting_idle_slot:
                continue
            if not q and active_slots >= self._pipeline_depth:
                continue
            slot = self.slots[model_id]
            if not (slot.scheduler.has_requests() and slot.scheduler.should_schedule()):
                continue
            # Phase-aware prefill gate: avoid colliding two heavy prefills/ViTs
            # while still letting decode slots overlap freely.
            if (
                self._max_concurrent_prefills is not None
                and not any(p.is_prefill for p in q)
                and in_flight_prefills >= self._max_concurrent_prefills
                and _slot_next_is_prefill(slot)
            ):
                continue
            ordered.append(slot)
        return ordered

    def _pick_complementary(
        self, candidates: list[EngineModelSlot]
    ) -> EngineModelSlot | None:
        in_flight = self._all_in_flight()
        if not self._worker.spatial_stats.enabled or not in_flight:
            return None
        in_flight_prefill = any(p.is_prefill for p in in_flight)
        in_flight_decode = any(not p.is_prefill for p in in_flight)
        if in_flight_prefill and not in_flight_decode:
            for slot in candidates:
                if not _slot_next_is_prefill(slot):
                    return slot
        elif in_flight_decode and not in_flight_prefill:
            for slot in candidates:
                if _slot_next_is_prefill(slot):
                    return slot
        return None

    def _pick_next_slot(
        self, stalled: set[str] | None = None
    ) -> EngineModelSlot | None:
        candidates = self._runnable_slots(stalled=stalled)
        if not candidates:
            return None
        if len(candidates) == 1:
            chosen = candidates[0]
            self._advance_rr_past(chosen.spec.model_id)
            return chosen

        if self._scheduling_policy == "gpu_time_drr":
            for mid, s in self.slots.items():
                if mid not in self._in_flight_models and not s.scheduler.has_requests():
                    self._deficit_ms[mid] = 0.0
            quantum = max(
                10.0,
                min(
                    200.0,
                    max(
                        self._ewma_decode_ms[s.spec.model_id]
                        / max(s.spec.gpu_time_weight, 1e-6)
                        for s in candidates
                    ),
                ),
            )
            max_def = max(self._deficit_ms[s.spec.model_id] for s in candidates)
            if max_def <= 0.0:
                shift = -max_def
                for s in candidates:
                    mid = s.spec.model_id
                    cap = 2.0 * quantum * s.spec.gpu_time_weight
                    self._deficit_ms[mid] = min(
                        cap,
                        self._deficit_ms[mid]
                        + shift
                        + quantum * s.spec.gpu_time_weight,
                    )
            ranked = sorted(
                candidates,
                key=lambda s: (
                    self._deficit_ms[s.spec.model_id] / s.spec.gpu_time_weight
                ),
                reverse=True,
            )
            complementary = self._pick_complementary(ranked)
            if (
                complementary is not None
                and self._deficit_ms[complementary.spec.model_id] > 0.0
            ):
                chosen = complementary
            else:
                chosen = ranked[0]
            self._advance_rr_past(chosen.spec.model_id)
            return chosen

        complementary = self._pick_complementary(candidates)
        chosen = complementary if complementary is not None else candidates[0]
        self._advance_rr_past(chosen.spec.model_id)
        return chosen

    def _advance_rr_past(self, model_id: str) -> None:
        idx = self._slot_order.index(model_id)
        self._next_slot_index = (idx + 1) % len(self._slot_order)

    def _fill_pipeline(self) -> None:
        stalled: set[str] = set()
        while True:
            slot = self._pick_next_slot(stalled=stalled)
            if slot is None:
                return
            # On a single serialized stream under gpu_time_drr, do not launch a
            # negative-deficit slow slot ahead of an in-flight fast slot that
            # still holds strictly higher normalized GPU-time credit.
            if (
                self._scheduling_policy == "gpu_time_drr"
                and not self._worker.spatial_stats.enabled
                and self._in_flight_models
            ):
                cand_mid = slot.spec.model_id
                cand_score = self._deficit_ms[cand_mid] / slot.spec.gpu_time_weight
                if cand_score < 0.0 and any(
                    (self._deficit_ms[mid] / self.slots[mid].spec.gpu_time_weight)
                    > cand_score
                    and self.slots[mid].scheduler.has_requests()
                    for mid in self._in_flight_models
                    if mid != cand_mid
                ):
                    stalled.add(cand_mid)
                    continue
            if not self._launch_slot(slot):
                stalled.add(slot.spec.model_id)

    def _has_peer_decoding(self, model_id: str) -> bool:
        for other_id, q in self._slot_queues.items():
            if other_id != model_id and any(not p.is_prefill for p in q):
                return True
        for other_id, other_slot in self.slots.items():
            if other_id == model_id:
                continue
            if any(
                req.num_computed_tokens >= req.num_prompt_tokens
                for req in other_slot.scheduler.running
            ):
                return True
        return False

    def _schedule_slot(self, model_id: str, scheduler: Scheduler) -> SchedulerOutput:
        limit = self._peer_aware_chunk_tokens
        if (
            limit is None
            or not scheduler.scheduler_config.enable_chunked_prefill
            or not self._has_peer_decoding(model_id)
        ):
            return scheduler.schedule()

        orig_budget = scheduler.max_num_scheduled_tokens
        # Ensure atomic unchunked multimodal items can progress in a single
        # schedule() call so finished/preempted cleanup events are never dropped.
        min_atomic = _min_atomic_schedule_tokens(scheduler)
        clamped = min(orig_budget, max(limit, min_atomic))
        if clamped >= orig_budget:
            return scheduler.schedule()
        try:
            scheduler.max_num_scheduled_tokens = clamped
            return scheduler.schedule()
        finally:
            scheduler.max_num_scheduled_tokens = orig_budget

    def _launch_slot(self, slot: EngineModelSlot) -> bool:
        model_id = slot.spec.model_id
        worker_slot = self._worker.slots[model_id]
        scheduler = slot.scheduler
        other_in_flight = [
            p for p in self._all_in_flight() if p.model_id != model_id
        ]
        pipelined = bool(self._in_flight_models)
        with use_slot_context(slot.spec, worker_slot.lane_id):
            self._flush_pending_aborts(model_id)
            schedule_start = monotonic() if self._enable_step_telemetry else 0.0
            scheduled = self._schedule_slot(model_id, scheduler)
            num_decode_reqs, num_prefill_tokens = _count_decode_and_prefill(
                scheduler, scheduled
            )
            cleaned = scheduled.finished_req_ids
            if scheduled.preempted_req_ids:
                cleaned = cleaned | scheduled.preempted_req_ids
            # Under AsyncScheduler, only skip a 0-token step if it carries no
            # runner cleanup side effects (finished/preempted, encoder cache
            # frees, block zeroing, or KV block copies).
            has_side_effects = bool(
                cleaned
                or scheduled.free_encoder_mm_hashes
                or getattr(scheduled, "new_block_ids_to_zero", None)
                or getattr(scheduled, "kv_cache_block_copies", None)
            )
            if (
                scheduled.total_num_scheduled_tokens == 0
                and not has_side_effects
                and self._slot_queues[model_id]
            ):
                return False
            telemetry: StepTelemetry | None = None
            if self._enable_step_telemetry:
                schedule_ms = (monotonic() - schedule_start) * 1_000
                telemetry = StepTelemetry(
                    step_id=self._next_step_id,
                    model_id=model_id,
                    slot_generation=slot.generation,
                    num_scheduled_tokens=scheduled.total_num_scheduled_tokens,
                    num_decode_reqs=num_decode_reqs,
                    num_prefill_tokens=num_prefill_tokens,
                    num_cleaned_requests=len(cleaned),
                    cpu_schedule_ms=schedule_ms,
                    pipelined=pipelined,
                )
            self._next_step_id += 1
            is_prefill = num_prefill_tokens > 0
            uses_graph = _step_may_replay_graph(scheduler, worker_slot, scheduled)
            wait_for_streams = []
            if other_in_flight:
                overlapped_any = False
                allow_all = (
                    self._worker.spatial_stats.configured_mode == "concurrent"
                    and self._worker.spatial_stats.enabled
                )
                for other in other_in_flight:
                    # Shared global CUDA/HIP Graph pool forbids concurrent
                    # Graph replays; per_slot isolated pools allow them.
                    graph_conflict = (
                        self._graph_pool_mode == "shared"
                        and other.uses_graph
                        and uses_graph
                    )
                    can_overlap = (
                        self._worker.spatial_stats.enabled
                        and not graph_conflict
                        and other.scheduled.total_num_scheduled_tokens > 0
                        and scheduled.total_num_scheduled_tokens > 0
                        and (allow_all or other.is_prefill != is_prefill)
                    )
                    if can_overlap:
                        overlapped_any = True
                    else:
                        other_stream = self._worker.slots[other.model_id].compute_stream
                        if (
                            other_stream is not None
                            and other_stream not in wait_for_streams
                        ):
                            wait_for_streams.append(other_stream)
                if overlapped_any and not wait_for_streams:
                    self._overlapped_steps += 1
                else:
                    self._serialized_steps += 1
            raw_output = self._worker.launch_slot_step(
                model_id,
                scheduled,
                telemetry=telemetry,
                wait_for_streams=wait_for_streams or None,
            )
        expected_ms = (
            self._ewma_prefill_ms[model_id]
            if is_prefill
            else self._ewma_decode_ms[model_id]
        )
        if self._scheduling_policy == "gpu_time_drr" and (
            scheduled.total_num_scheduled_tokens > 0
        ):
            other_active = any(
                other_id != model_id
                and (
                    other_id in self._in_flight_models
                    or self.slots[other_id].scheduler.has_requests()
                )
                for other_id in self._slot_order
            )
            if other_active:
                self._deficit_ms[model_id] -= expected_ms
            else:
                self._deficit_ms[model_id] = 0.0
        launch_order = self._next_launch_order
        self._next_launch_order += 1
        event = (
            getattr(raw_output, "copy_event", None)
            if isinstance(raw_output, AsyncModelRunnerOutput)
            else None
        )
        has_waiter = False
        waiter = self._waiters.get(model_id)
        if event is not None and waiter is not None:
            waiter.submit(launch_order, event)
            has_waiter = True
        self._slot_queues[model_id].append(
            _PendingSlotStep(
                model_id,
                slot,
                scheduled,
                raw_output,
                len(cleaned),
                launch_order=launch_order,
                is_prefill=is_prefill,
                uses_graph=uses_graph,
                has_waiter=has_waiter,
            )
        )
        self._in_flight_models.add(model_id)
        return True

    def _drain_ready_queue(self) -> None:
        active_orders = {p.launch_order for p in self._all_in_flight()}
        while True:
            try:
                _, order = self._ready_queue.get_nowait()
                if order in active_orders:
                    self._ready_orders.add(order)
            except Empty:
                return

    def _find_ready(self) -> _PendingSlotStep | None:
        self._drain_ready_queue()
        # Only inspect per-slot queue heads: strict FIFO within each slot,
        # out-of-order across slots.
        ready = [
            p
            for p in self._queue_heads()
            if p.launch_order in self._ready_orders or p.is_ready()
        ]
        if not ready:
            return None
        return min(ready, key=lambda p: p.launch_order)

    def _pop_ready_or_wait(self) -> _PendingSlotStep:
        pending = self._find_ready()
        if pending is None:
            heads = self._queue_heads()
            if all(p.has_waiter for p in heads):
                # Event-driven blocking wait: woken by whichever slot's
                # copy_event.synchronize() finishes first (0% polling CPU).
                while (pending := self._find_ready()) is None:
                    _, order = self._ready_queue.get()
                    if any(p.launch_order == order for p in self._all_in_flight()):
                        self._ready_orders.add(order)
            elif len(heads) > 1 and self._worker.spatial_stats.enabled:
                # Non-blocking multi-stream poll (avoids ROCm blocking sync
                # lock contention while harvesting whichever stream finishes first).
                while (pending := self._find_ready()) is None:
                    sleep(0.00015)
            else:
                target = min(heads, key=lambda p: p.launch_order)
                event = (
                    getattr(target.raw_output, "copy_event", None)
                    if isinstance(target.raw_output, AsyncModelRunnerOutput)
                    else None
                )
                if event is not None:
                    event.synchronize()
                    pending = self._find_ready() or target
                else:
                    pending = target
        heads = self._queue_heads()
        oldest_order = min(p.launch_order for p in heads)
        if pending.launch_order > oldest_order:
            self._out_of_order_completions += 1
        self._pop_queue_head(pending)
        return pending

    def _finalize_step(
        self, pending: _PendingSlotStep, outputs: list[CoopRequestOutput]
    ) -> CoopStepResult:
        worker_slot = self._worker.slots[pending.model_id]
        scheduler = pending.slot.scheduler
        raw_output = pending.raw_output
        with use_slot_context(pending.slot.spec, worker_slot.lane_id):
            if isinstance(raw_output, AsyncModelRunnerOutput):
                model_output = raw_output.get_output()
            else:
                model_output = raw_output
        outputs.extend(self._apply_cancellations(exclude_models=self._in_flight_models))
        with use_slot_context(pending.slot.spec, worker_slot.lane_id):
            # Apply cancellations targeting this slot immediately before
            # update_from_output() even under AsyncScheduler(depth=2) where a
            # subsequent step is already in flight.
            slot_cancels = self._apply_cancellations(only_model=pending.model_id)
            if slot_cancels:
                outputs.extend(slot_cancels)
                self._maintain_dirty = True
            self._flush_pending_aborts(pending.model_id)
            updated = scheduler.update_from_output(pending.scheduled, model_output)
            for batch in updated.values():
                for output in batch.outputs:
                    handle = self._requests.get(output.request_id)
                    if handle is None:
                        continue
                    if output.finished:
                        self._retire(output.request_id)
                        self._maintain_dirty = True
                    outputs.append(CoopRequestOutput(handle, output))
        return CoopStepResult(
            pending.model_id,
            pending.scheduled.total_num_scheduled_tokens,
            pending.cleaned_count,
            outputs,
        )

    def run_until_complete(self) -> Iterator[CoopStepResult]:
        """Yield steps until all admitted requests and their cleanup are drained."""
        idle_steps = 0
        while True:
            result = self.step()
            if result.model_id is None:
                if result.outputs:
                    yield result
                return
            if (
                result.num_scheduled_tokens
                or result.num_cleaned_requests
                or result.outputs
            ):
                idle_steps = 0
            else:
                idle_steps += 1
                if idle_steps >= len(self._slot_order):
                    error = RuntimeError(
                        "Coop scheduler made no progress in a full round"
                    )
                    self._fail(error)
                    raise error
            yield result

    def _apply_cancellations(
        self,
        *,
        exclude_models: set[str] | None = None,
        only_model: str | None = None,
    ) -> list[CoopRequestOutput]:
        excluded = exclude_models or set()
        by_model: dict[str, list[str]] = defaultdict(list)
        with self._cancel_lock:
            deferred: set[str] = set()
            for internal_id in self._pending_cancellations:
                handle = self._requests.get(internal_id)
                if handle is None:
                    continue
                if only_model is not None:
                    if handle.model_id == only_model:
                        by_model[handle.model_id].append(internal_id)
                    else:
                        deferred.add(internal_id)
                elif handle.model_id in excluded:
                    deferred.add(internal_id)
                else:
                    by_model[handle.model_id].append(internal_id)
            self._pending_cancellations = deferred
        outputs = []
        for model_id, request_ids in by_model.items():
            finished = self.slots[model_id].scheduler.finish_requests(
                request_ids, RequestStatus.FINISHED_ABORTED
            )
            for request in finished:
                handle = self._retire(request.request_id)
                if handle is None:
                    continue
                output = EngineCoreOutput(
                    request.request_id, [], finish_reason=FinishReason.ABORT
                )
                outputs.append(CoopRequestOutput(handle, output))
        return outputs

    def _retire(self, internal_id: str) -> RequestHandle | None:
        with self._cancel_lock:
            self._pending_cancellations.discard(internal_id)
            return self._requests.remove(internal_id)

    @property
    def failed(self) -> bool:
        return self._failed

    def check_owner_thread(self) -> None:
        if get_ident() != self._owner_thread:
            raise RuntimeError("Coop engine operations require the owner thread")

    def check_running(self) -> None:
        self.check_owner_thread()
        if self._failed:
            raise RuntimeError("Coop engine has failed")
        if self._closed:
            raise RuntimeError("Coop engine is closed")

    def _fail(self, error: BaseException) -> None:
        self._failed = True
        clear_frames(error.__traceback__)
        try:
            self.close()
        except Exception:
            logger.exception("Failed to clean up Coop engine after an error")

    def close(self) -> None:
        """Release all slots and discard their pending requests."""
        self.check_owner_thread()
        for q in self._slot_queues.values():
            q.clear()
        self._in_flight_models.clear()
        self._pending_aborts.clear()
        self._ready_orders.clear()
        with self._cancel_lock:
            self._closed = True
            self._pending_cancellations.clear()
            self._requests.clear()
        self._cleanup.close()
