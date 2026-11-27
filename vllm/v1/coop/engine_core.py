# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Lock, get_ident
from traceback import clear_frames

from msgspec.structs import replace

from vllm.logger import init_logger
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.slot import EngineModelSlot, RequestHandle, RequestRegistry
from vllm.v1.coop.worker import CoopMultiModelWorker, use_slot_context
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

logger = init_logger(__name__)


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


class CoopEngineCore:
    """Run native scheduler steps serially across eager model slots."""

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
        try:
            self._worker = CoopMultiModelWorker(config)
            self._cleanup.callback(self._worker.close)
            self._cleanup.callback(self.slots.clear)
            for worker_slot in self._worker.slots.values():
                spec = worker_slot.spec
                cfg = spec.vllm_config
                cache = worker_slot.scheduler_kv_cache_config
                assert cache is not None
                with use_slot_context(spec, worker_slot.lane_id):
                    if not cache.kv_cache_groups:
                        cfg.scheduler_config.enable_chunked_prefill = False
                    manager = StructuredOutputManager(cfg)
                    self._cleanup.callback(manager.clear_backend)
                    block_size, hash_block_size = resolve_kv_cache_block_sizes(
                        cache, cfg
                    )
                    scheduler = Scheduler(
                        cfg,
                        cache,
                        manager,
                        block_size=block_size,
                        hash_block_size=hash_block_size,
                    )
                    self._cleanup.callback(scheduler.shutdown)
                self.slots[spec.model_id] = EngineModelSlot(spec, scheduler)
        except BaseException as error:
            self._fail(error)
            raise

    def add_request(self, model_id: str, request: EngineCoreRequest) -> RequestHandle:
        """Admit a preprocessed text request with an external request ID."""
        self._check_running()
        slot = self.slots[model_id]
        scheduler = slot.scheduler
        if scheduler.get_num_unfinished_requests() >= slot.spec.max_queued_reqs:
            raise ValueError(f"Coop slot {model_id!r} has reached max_queued_reqs")
        params = request.sampling_params
        if (
            params is None
            or params.n != 1
            or params.max_tokens is None
            or params.structured_outputs is not None
            or request.pooling_params is not None
            or request.lora_request is not None
            or request.mm_features
            or request.prompt_embeds is not None
            or request.resumable
            or request.abort_immediately
        ):
            raise ValueError("Coop requires a single text generation request")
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

    def cancel(self, handle: RequestHandle) -> bool:
        """Queue cancellation of a live admission. May be called from any thread."""
        internal_id = handle.internal_request_id
        with self._cancel_lock:
            if self._requests.get(internal_id) != handle:
                return False
            self._pending_cancellations.add(internal_id)
            return True

    def step(self) -> CoopStepResult:
        """Advance one runnable slot and return native request outputs."""
        self._check_running()
        try:
            outputs = self._apply_cancellations()
            for _ in self._slot_order:
                index = self._next_slot_index
                model_id = self._slot_order[index]
                self._next_slot_index = (index + 1) % len(self._slot_order)
                slot = self.slots[model_id]
                if slot.scheduler.has_requests():
                    return self._step_slot(slot, outputs)
            return CoopStepResult(None, 0, 0, outputs)
        except BaseException as error:
            self._fail(error)
            raise

    def _step_slot(
        self, slot: EngineModelSlot, outputs: list[CoopRequestOutput]
    ) -> CoopStepResult:
        model_id = slot.spec.model_id
        worker_slot = self._worker.slots[model_id]
        scheduler = slot.scheduler
        with use_slot_context(slot.spec, worker_slot.lane_id):
            scheduled = scheduler.schedule()
            model_output = self._worker.run_slot_step(model_id, scheduled)
            outputs.extend(self._apply_cancellations())
            updated = scheduler.update_from_output(scheduled, model_output)
            for batch in updated.values():
                for output in batch.outputs:
                    handle = self._requests.get(output.request_id)
                    assert handle is not None
                    if output.finished:
                        self._retire(output.request_id)
                    outputs.append(CoopRequestOutput(handle, output))
        cleaned = scheduled.finished_req_ids
        if scheduled.preempted_req_ids:
            cleaned = cleaned | scheduled.preempted_req_ids
        return CoopStepResult(
            model_id,
            scheduled.total_num_scheduled_tokens,
            len(cleaned),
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

    def _apply_cancellations(self) -> list[CoopRequestOutput]:
        with self._cancel_lock:
            pending, self._pending_cancellations = self._pending_cancellations, set()
        by_model: dict[str, list[str]] = defaultdict(list)
        for internal_id in pending:
            handle = self._requests.get(internal_id)
            assert handle is not None
            by_model[handle.model_id].append(internal_id)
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

    def _check_owner_thread(self) -> None:
        if get_ident() != self._owner_thread:
            raise RuntimeError("Coop engine operations require the owner thread")

    def _check_running(self) -> None:
        self._check_owner_thread()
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
        self._check_owner_thread()
        with self._cancel_lock:
            self._closed = True
            self._pending_cancellations.clear()
            self._requests.clear()
        self._cleanup.close()
