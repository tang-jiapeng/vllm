# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from threading import Lock, get_ident
from time import monotonic
from traceback import clear_frames

from msgspec.structs import replace

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams, SamplingType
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
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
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


@dataclass(frozen=True)
class _PendingSlotStep:
    model_id: str
    slot: EngineModelSlot
    scheduled: SchedulerOutput
    raw_output: ModelRunnerOutput | AsyncModelRunnerOutput
    cleaned_count: int
    is_prefill: bool = False
    uses_graph: bool = False


def _step_may_replay_graph(
    scheduler: Scheduler,
    worker_slot: WorkerModelSlot,
    scheduled: SchedulerOutput,
) -> bool:
    """Mirror native decode_graph_eligible conservatively for shared-pool safety."""
    if not worker_slot.graph_captured or not scheduled.total_num_scheduled_tokens:
        return False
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
        self._pipeline_depth = (
            2 if config.async_pipeline and len(self._slot_order) > 1 else 1
        )
        self._in_flight: deque[_PendingSlotStep] = deque()
        self._in_flight_models: set[str] = set()
        self._next_step_id = 0
        self._overlapped_steps = 0
        self._serialized_steps = 0
        self._memory_controller: VMMKVPoolController | None = None
        try:
            self._worker = CoopMultiModelWorker(config)
            self._cleanup.callback(self._worker.close)
            self._cleanup.callback(self.slots.clear)
            self._cleanup.callback(self._shutdown_schedulers)
            for worker_slot in self._worker.slots.values():
                scheduler, gate, manager = self._build_scheduler(worker_slot)
                self.slots[worker_slot.spec.model_id] = EngineModelSlot(
                    worker_slot.spec,
                    scheduler,
                    committed_block_gate=gate,
                    structured_output_manager=manager,
                )
            if config.elastic_mode != "static":
                self._memory_controller = VMMKVPoolController(
                    self._worker,
                    self._replace_scheduler,
                    allow_active_shrink=config.elastic_mode == "shared_vmm",
                    idle_after_ms=config.reclaim_idle_after_ms,
                    active_headroom_blocks=config.active_shrink_headroom_blocks,
                )
        except BaseException as error:
            self._fail(error)
            raise

    def _build_scheduler(
        self, worker_slot: WorkerModelSlot
    ) -> tuple[Scheduler, CommittedBlockGate | None, StructuredOutputManager]:
        spec = worker_slot.spec
        cfg = spec.vllm_config
        cache = worker_slot.scheduler_kv_cache_config
        assert cache is not None
        with use_slot_context(spec, worker_slot.lane_id):
            if not cache.kv_cache_groups:
                cfg.scheduler_config.enable_chunked_prefill = False
            manager = StructuredOutputManager(cfg)
            block_size, hash_block_size = resolve_kv_cache_block_sizes(cache, cfg)
            scheduler = Scheduler(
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
        return scheduler, gate, manager

    def _replace_scheduler(self, slot: EngineModelSlot) -> None:
        slot.scheduler.shutdown()
        if slot.structured_output_manager is not None:
            slot.structured_output_manager.clear_backend()
        worker_slot = self._worker.slots[slot.spec.model_id]
        (
            slot.scheduler,
            slot.committed_block_gate,
            slot.structured_output_manager,
        ) = self._build_scheduler(worker_slot)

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
            or request.mm_features
            or request.prompt_embeds is not None
            or request.resumable
            or request.abort_immediately
        ):
            raise ValueError("Coop requires a single text generation request")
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

        if (
            self._memory_controller is not None
            and self._worker.slots[model_id].memory.state is SlotState.IDLE_RECLAIMED
        ):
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
                block_hasher=None,
            )
        except BaseException:
            self._retire(handle.internal_request_id)
            raise
        try:
            scheduler.add_request(native_request)
        except BaseException as error:
            self._fail(error)
            raise
        return handle

    def abort_requests(self, model_id: str, internal_ids: list[str]) -> None:
        """Clean up requests whose outputs have already been finalized."""
        self.check_running()
        if model_id in self._in_flight_models:
            raise RuntimeError(
                f"Cannot abort finalized requests while slot {model_id!r} is in flight"
            )
        for request in self.slots[model_id].scheduler.finish_requests(
            internal_ids, RequestStatus.FINISHED_ABORTED
        ):
            self._retire(request.request_id)

    def cancel(self, handle: RequestHandle) -> bool:
        """Queue cancellation of a live admission. May be called from any thread."""
        internal_id = handle.internal_request_id
        with self._cancel_lock:
            if self._requests.get(internal_id) != handle:
                return False
            self._pending_cancellations.add(internal_id)
            return True

    def drain_telemetry(self, *, wait: bool = False) -> list[StepTelemetry]:
        """Return completed GPU step timings in submission order."""
        self.check_running()
        return self._worker.step_timer.harvest_ready(wait=wait)

    def has_unfinished_requests(self) -> bool:
        """Return whether any slot has queued, running, or in-flight work."""
        self.check_running()
        return bool(self._in_flight) or any(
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
        )

    def step(self) -> CoopStepResult:
        """Advance one runnable slot and return native request outputs."""
        self.check_running()
        try:
            outputs = self._apply_cancellations(exclude_models=self._in_flight_models)
            if self._memory_controller is not None:
                self._memory_controller.maintain(
                    self.slots,
                    monotonic(),
                    in_flight_models=self._in_flight_models,
                )
            self._fill_pipeline()
            if not self._in_flight:
                return CoopStepResult(None, 0, 0, outputs)
            return self._finalize_oldest(outputs)
        except BaseException as error:
            self._fail(error)
            raise

    def _pick_next_slot(self) -> EngineModelSlot | None:
        for _ in self._slot_order:
            index = self._next_slot_index
            model_id = self._slot_order[index]
            self._next_slot_index = (index + 1) % len(self._slot_order)
            if model_id in self._in_flight_models:
                continue
            slot = self.slots[model_id]
            if slot.scheduler.has_requests():
                return slot
        return None

    def _fill_pipeline(self) -> None:
        while len(self._in_flight) < self._pipeline_depth:
            slot = self._pick_next_slot()
            if slot is None:
                return
            self._launch_slot(slot)

    def _launch_slot(self, slot: EngineModelSlot) -> None:
        model_id = slot.spec.model_id
        worker_slot = self._worker.slots[model_id]
        scheduler = slot.scheduler
        pipelined = bool(self._in_flight)
        with use_slot_context(slot.spec, worker_slot.lane_id):
            schedule_start = monotonic()
            scheduled = scheduler.schedule()
            schedule_ms = (monotonic() - schedule_start) * 1_000
            num_decode_reqs, num_prefill_tokens = _count_decode_and_prefill(
                scheduler, scheduled
            )
            cleaned = scheduled.finished_req_ids
            if scheduled.preempted_req_ids:
                cleaned = cleaned | scheduled.preempted_req_ids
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
            wait_for_stream = None
            if self._in_flight:
                prev = self._in_flight[-1]
                # Slots share the process-global CUDA/HIP Graph pool; never
                # overlap two Graph replays concurrently across streams.
                complementary = (
                    prev.is_prefill != is_prefill
                    and not (prev.uses_graph and uses_graph)
                    and prev.scheduled.total_num_scheduled_tokens > 0
                    and scheduled.total_num_scheduled_tokens > 0
                )
                if self._worker.spatial_stats.enabled and complementary:
                    self._overlapped_steps += 1
                else:
                    wait_for_stream = self._worker.slots[prev.model_id].compute_stream
                    self._serialized_steps += 1
            raw_output = self._worker.launch_slot_step(
                model_id,
                scheduled,
                telemetry=telemetry,
                wait_for_stream=wait_for_stream,
            )
        self._in_flight.append(
            _PendingSlotStep(
                model_id,
                slot,
                scheduled,
                raw_output,
                len(cleaned),
                is_prefill,
                uses_graph,
            )
        )
        self._in_flight_models.add(model_id)

    def _finalize_oldest(self, outputs: list[CoopRequestOutput]) -> CoopStepResult:
        pending = self._in_flight.popleft()
        self._in_flight_models.remove(pending.model_id)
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
            updated = scheduler.update_from_output(pending.scheduled, model_output)
            for batch in updated.values():
                for output in batch.outputs:
                    handle = self._requests.get(output.request_id)
                    assert handle is not None
                    if output.finished:
                        self._retire(output.request_id)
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
        self, *, exclude_models: set[str] | None = None
    ) -> list[CoopRequestOutput]:
        excluded = exclude_models or set()
        by_model: dict[str, list[str]] = defaultdict(list)
        with self._cancel_lock:
            deferred: set[str] = set()
            for internal_id in self._pending_cancellations:
                handle = self._requests.get(internal_id)
                assert handle is not None
                if handle.model_id in excluded:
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
                assert handle is not None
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
        self._in_flight.clear()
        self._in_flight_models.clear()
        with self._cancel_lock:
            self._closed = True
            self._pending_cancellations.clear()
            self._requests.clear()
        self._cleanup.close()
