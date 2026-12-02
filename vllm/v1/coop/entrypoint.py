# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from traceback import clear_frames
from typing import Any

from msgspec.structs import replace

from vllm.exceptions import VLLMValidationError
from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers import renderer_from_config
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.renderers.params import ChatParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.engine_core import CoopEngineCore, CoopStepResult
from vllm.v1.coop.memory import ElasticStats, MemoryLedgerSnapshot
from vllm.v1.coop.slot import RequestHandle
from vllm.v1.coop.telemetry import SpatialStats, StepTelemetry
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

logger = init_logger(__name__)


@dataclass(frozen=True)
class CoopOutput:
    """A native request output associated with a model and admission."""

    handle: RequestHandle
    output: RequestOutput

    @property
    def model_id(self) -> str:
        return self.handle.model_id

    @property
    def request_id(self) -> str:
        return self.handle.external_request_id

    @property
    def cancelled(self) -> bool:
        return self.output.outputs[0].finish_reason == str(FinishReason.ABORT)


def _abort_all_requests(output_processor: OutputProcessor) -> None:
    output_processor.abort_requests(
        list(output_processor.request_states), internal=True
    )


def render_slot_chat(
    renderer: Any,
    model_config: Any,
    messages: list[Any],
    *,
    add_generation_prompt: bool = True,
) -> str | EngineInput:
    """Render text or multimodal chat messages using a slot's renderer."""
    has_structured_content = any(
        not isinstance(msg.get("content", ""), str) for msg in messages
    )
    if model_config.supports_multimodal_inputs or has_structured_content:
        _, (eng_input,) = renderer.render_chat(
            [messages],
            ChatParams(
                chat_template_kwargs={"add_generation_prompt": add_generation_prompt}
            ),
        )
        return eng_input
    tokenizer = renderer.tokenizer
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        assert isinstance(rendered, str)
        return rendered
    lines = [f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in messages]
    if add_generation_prompt:
        lines.append("assistant:")
    return "\n".join(lines)


def clone_completion_output(choice: CompletionOutput) -> CompletionOutput:
    """Shallow-copy a CompletionOutput and its mutable per-step lists."""
    cloned = copy(choice)
    cloned.token_ids = list(choice.token_ids)
    if choice.logprobs is not None:
        cloned.logprobs = list(choice.logprobs)
    return cloned


def is_unrendered_multimodal_prompt(prompt: Any) -> bool:
    """Return whether `prompt` requires multimodal processor access during prep."""
    if not isinstance(prompt, dict):
        return False
    if prompt.get("type") in ("token", "multimodal", "embeds"):
        return False
    return bool(prompt.get("multi_modal_data"))


def prepare_slot_request(
    processor: InputProcessor,
    request_id: str,
    prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
    sampling_params: SamplingParams,
) -> tuple[EngineCoreRequest, str | None]:
    """Preprocess a prompt into an EngineCoreRequest off the GPU owner thread."""
    # InputProcessor deep-copies params for generation and tokenizer updates.
    sampling_params = replace(sampling_params, skip_clone=False)
    model_config = processor.model_config
    renderer = processor.renderer
    if renderer.tokenizer is None and (
        sampling_params.stop or sampling_params.bad_words
    ):
        raise ValueError("Stop strings and bad words require a tokenizer")
    if isinstance(prompt, dict) and prompt.get("type") in (
        "token",
        "multimodal",
        "embeds",
    ):
        rendered: Any = prompt
    else:
        if isinstance(prompt, list):
            native_prompt: Any = TokensPrompt(prompt_token_ids=list(prompt))
        else:
            native_prompt = prompt
        (rendered,) = renderer.render_cmpl(
            [parse_model_prompt(model_config, native_prompt)]
        )
    request = processor.process_inputs(
        request_id, rendered, sampling_params, supported_tasks=("generate",)
    )
    # Text-only slots on multimodal architectures route tokens through the
    # text embedding; reject out-of-vocab placeholder IDs in that mode.
    if (
        model_config.is_multimodal_model
        and not model_config.supports_multimodal_inputs
    ):
        assert request.prompt_token_ids is not None
        if max(request.prompt_token_ids) >= model_config.get_vocab_size():
            raise VLLMValidationError(
                "Coop prompt contains a token outside the model vocabulary",
                parameter="prompt_token_ids",
            )
    return request, rendered.get("prompt")


@dataclass
class _FrontendSlot:
    input_processor: InputProcessor
    output_processor: OutputProcessor


class CoopOfflineRunner:
    """Experimental offline generation across single-GPU Coop slots."""

    def __init__(self, config: CoopConfig, *, own_renderers: bool = True) -> None:
        self._cleanup = ExitStack()
        self._slots: dict[str, _FrontendSlot] = {}
        self._external_renderers: list[Any] = []
        try:
            self._engine = CoopEngineCore(config)
            self._cleanup.callback(self._engine.close)
            self._cleanup.callback(self._slots.clear)
            for spec in config.slots:
                cfg = spec.vllm_config
                renderer = renderer_from_config(cfg)
                # In-process Coop has no P1 receiver cache; switch sender caches
                # to processor-only so repeated media always include full data.
                if hasattr(renderer, "_join_mm_warmup"):
                    renderer._join_mm_warmup()
                mm_cache = getattr(renderer, "_mm_processor_cache", None)
                if mm_cache is not None and not isinstance(
                    mm_cache, MultiModalProcessorOnlyCache
                ):
                    renderer._mm_processor_cache = renderer._mm_processor_only_cache
                if own_renderers:
                    self._cleanup.callback(renderer.shutdown)
                else:
                    self._external_renderers.append(renderer)
                input_processor = InputProcessor(cfg, renderer)
                output_processor = OutputProcessor(
                    renderer.tokenizer,
                    collect_stats=False,
                    stream_interval=cfg.scheduler_config.stream_interval,
                )
                self._cleanup.callback(_abort_all_requests, output_processor)
                self._slots[spec.model_id] = _FrontendSlot(
                    input_processor, output_processor
                )
        except BaseException as error:
            if not own_renderers:
                for renderer in reversed(self._external_renderers):
                    renderer.shutdown()
                self._external_renderers.clear()
            self._close_after_error(error)
            raise

    def render_chat(
        self,
        model_id: str,
        messages: list[Any],
        *,
        add_generation_prompt: bool = True,
    ) -> str | EngineInput:
        """Render text or multimodal chat messages for `model_id`."""
        if model_id not in self._slots:
            raise KeyError(f"Unknown model_id {model_id!r}")
        slot = self._slots[model_id]
        return render_slot_chat(
            slot.input_processor.renderer,
            slot.input_processor.model_config,
            messages,
            add_generation_prompt=add_generation_prompt,
        )

    def add_request(
        self,
        model_id: str,
        request_id: str,
        prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
        sampling_params: SamplingParams,
    ) -> RequestHandle:
        """Enqueue one text, token-ID, or multimodal prompt."""
        self._engine.check_admission(model_id)
        slot = self._slots[model_id]
        request, prompt_text = prepare_slot_request(
            slot.input_processor, request_id, prompt, sampling_params
        )
        return self.add_prepared_request(
            model_id, request, prompt_text, register_output=True
        )

    def add_prepared_request(
        self,
        model_id: str,
        request: EngineCoreRequest,
        prompt_text: str | None,
        *,
        register_output: bool = True,
    ) -> RequestHandle:
        """Admit a pre-tokenized EngineCoreRequest on the owner thread."""
        self._engine.check_admission(model_id)
        try:
            handle = self._engine.add_request(model_id, request)
        except BaseException as error:
            if self._engine.failed:
                self._close_after_error(error)
            raise
        if register_output:
            internal_id = handle.internal_request_id
            try:
                self.register_output_request(
                    model_id, internal_id, request, prompt_text
                )
            except BaseException:
                self._slots[model_id].output_processor.abort_requests(
                    [internal_id], internal=True
                )
                self._engine.abort_requests(model_id, [internal_id])
                raise
        return handle

    def register_output_request(
        self,
        model_id: str,
        internal_id: str,
        request: EngineCoreRequest,
        prompt_text: str | None,
    ) -> None:
        """Register request state in the slot's OutputProcessor."""
        params = request.sampling_params
        assert params is not None
        outputs = self._slots[model_id].output_processor
        outputs.add_request(
            replace(
                request,
                request_id=internal_id,
                external_req_id=request.request_id,
            ),
            prompt_text,
            queue=RequestOutputCollector(params.output_kind, internal_id),
        )

    def abort_requests(self, model_id: str, internal_ids: list[str]) -> None:
        """Abort requests on the owner thread (safe even if slot is in flight)."""
        self._engine.abort_requests(model_id, internal_ids)

    def cancel(self, handle: RequestHandle) -> bool:
        """Queue cancellation of a live request, from any thread."""
        return self._engine.cancel(handle)

    def drain_telemetry(self, *, wait: bool = False) -> list[StepTelemetry]:
        """Return completed GPU step timings in submission order."""
        return self._engine.drain_telemetry(wait=wait)

    def has_unfinished_requests(self) -> bool:
        """Return whether any slot has queued, running, or in-flight work."""
        return self._engine.has_unfinished_requests()

    def memory_ledger(self) -> MemoryLedgerSnapshot:
        """Return the current KV cache budget and per-slot physical charges."""
        return self._engine.memory_ledger()

    def elastic_stats(self) -> ElasticStats:
        """Return completed elastic cache maintenance statistics."""
        return self._engine.elastic_stats()

    def spatial_stats(self) -> SpatialStats:
        """Return profiling-gated spatial co-execution state and counters."""
        return self._engine.spatial_stats()

    def step(self) -> list[CoopOutput]:
        """Advance at most one slot and return newly available outputs."""
        self._engine.check_running()
        try:
            return self._process_step(self._engine.step(), final_only=False)
        except BaseException as error:
            self._close_after_error(error)
            raise

    def has_event_waiters_for_all_in_flight(self) -> bool:
        """Return whether all in-flight GPU steps will signal wakeup via waiters."""
        return self._engine.has_event_waiters_for_all_in_flight()

    def set_wakeup_event(self, wakeup: Any) -> None:
        """Bind an external owner wakeup event to engine completion waiters."""
        self._engine.set_wakeup_event(wakeup)

    def poll_step(self) -> list[CoopOutput]:
        """Advance runnable slots and harvest one ready step without blocking."""
        self._engine.check_running()
        try:
            return self._process_step(self._engine.poll_step(), final_only=False)
        except BaseException as error:
            self._close_after_error(error)
            raise

    def poll_steps(self) -> list[CoopOutput]:
        """Advance runnable slots, harvest all ready steps, and refill GPU."""
        self._engine.check_running()
        try:
            outputs: list[CoopOutput] = []
            for step in self._engine.poll_steps():
                outputs.extend(self._process_step(step, final_only=False))
            return outputs
        except BaseException as error:
            self._close_after_error(error)
            raise

    def maintain_idle(self) -> None:
        """Advance idle elastic maintenance timers when no requests are active."""
        self._engine.check_running()
        try:
            self._engine.maintain_idle()
        except BaseException as error:
            self._close_after_error(error)
            raise

    def run_until_complete(self) -> list[CoopOutput]:
        """Drain admitted work and return its terminal outputs."""
        self._engine.check_running()
        outputs = []
        try:
            for step in self._engine.run_until_complete():
                outputs.extend(self._process_step(step, final_only=True))
        except BaseException as error:
            self._close_after_error(error)
            raise
        return outputs

    def poll_raw_steps(self) -> list[CoopStepResult]:
        """Harvest ready raw GPU step outputs and immediately refill slots."""
        self._engine.check_running()
        try:
            return self._engine.poll_steps()
        except BaseException as error:
            self._close_after_error(error)
            raise

    def process_raw_step(
        self, step: CoopStepResult, *, final_only: bool = False
    ) -> tuple[list[CoopOutput], list[tuple[str, list[str]]]]:
        """Detokenize a raw step result and return (outputs, pending_aborts)."""
        outputs: list[CoopOutput] = []
        aborts: list[tuple[str, list[str]]] = []
        for entry in step.outputs:
            handle = entry.handle
            processor = self._slots[handle.model_id].output_processor
            internal_id = handle.internal_request_id
            state = processor.request_states.get(internal_id)
            if state is None:
                continue
            output_kind = state.output_kind
            collector = state.queue
            assert collector is not None
            cancelled = entry.output.finish_reason == FinishReason.ABORT
            if cancelled:
                collector.get_nowait()
                processor.abort_requests([internal_id], internal=True)
            else:
                processed = processor.process_outputs([entry.output])
                if processed.reqs_to_abort:
                    aborts.append((handle.model_id, list(processed.reqs_to_abort)))
            finished = not processor.has_request(internal_id)
            if final_only and not finished:
                continue
            output = collector.get_nowait()
            if output is not None:
                assert isinstance(output, RequestOutput)
                if cancelled:
                    # The native abort output can flush undelivered detokenizer state.
                    output.outputs = [
                        CompletionOutput(
                            index=0,
                            text="",
                            token_ids=[],
                            cumulative_logprob=None,
                            logprobs=None,
                            finish_reason=str(FinishReason.ABORT),
                        )
                    ]
                    output.prompt_logprobs = None
                    output.prompt_token_id_logprobs = None
                if finished or cancelled or output_kind == RequestOutputKind.DELTA:
                    # DELTA outputs allocate fresh CompletionOutputs per step.
                    outputs.append(CoopOutput(handle, output))
                else:
                    # Nonterminal cumulative outputs share live token/logprob lists.
                    cloned = copy(output)
                    cloned.outputs = [
                        clone_completion_output(c) for c in output.outputs
                    ]
                    outputs.append(CoopOutput(handle, cloned))
        return outputs, aborts

    def _process_step(
        self, step: CoopStepResult, *, final_only: bool
    ) -> list[CoopOutput]:
        outputs, aborts = self.process_raw_step(step, final_only=final_only)
        for model_id, req_ids in aborts:
            self._engine.abort_requests(model_id, req_ids)
        return outputs

    def close(self) -> None:
        """Close all slots on the owning thread."""
        self._engine.check_owner_thread()
        self._cleanup.close()

    def __enter__(self) -> "CoopOfflineRunner":
        self._engine.check_running()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _close_after_error(self, error: BaseException) -> None:
        clear_frames(error.__traceback__)
        try:
            self._cleanup.close()
        except Exception:
            logger.exception("Failed to clean up Coop offline runner after an error")
