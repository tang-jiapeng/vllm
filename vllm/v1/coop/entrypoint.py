# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from traceback import clear_frames

from msgspec.structs import replace

from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers import renderer_from_config
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import SamplingParams, SamplingType
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.engine_core import CoopEngineCore, CoopStepResult
from vllm.v1.coop.slot import RequestHandle
from vllm.v1.engine import FinishReason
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


@dataclass
class _FrontendSlot:
    input_processor: InputProcessor
    output_processor: OutputProcessor


class CoopOfflineRunner:
    """Experimental offline text generation across eager single-GPU slots."""

    def __init__(self, config: CoopConfig) -> None:
        self._cleanup = ExitStack()
        self._slots: dict[str, _FrontendSlot] = {}
        try:
            self._engine = CoopEngineCore(config)
            self._cleanup.callback(self._engine.close)
            self._cleanup.callback(self._slots.clear)
            for spec in config.slots:
                cfg = spec.vllm_config
                renderer = renderer_from_config(cfg)
                self._cleanup.callback(renderer.shutdown)
                input_processor = InputProcessor(cfg, renderer)
                output_processor = OutputProcessor(
                    renderer.tokenizer,
                    collect_stats=False,
                    stream_interval=cfg.scheduler_config.stream_interval,
                )
                self._cleanup.callback(
                    output_processor.abort_requests,
                    output_processor.request_states.keys(),
                    internal=True,
                )
                self._slots[spec.model_id] = _FrontendSlot(
                    input_processor, output_processor
                )
        except BaseException as error:
            self._close_after_error(error)
            raise

    def add_request(
        self,
        model_id: str,
        request_id: str,
        prompt: str | list[int] | TokensPrompt,
        sampling_params: SamplingParams,
    ) -> RequestHandle:
        """Enqueue one text prompt or an explicit list of token IDs."""
        self._engine.check_admission(model_id)
        if not isinstance(request_id, str):
            raise TypeError("request_id must be a string")
        if not isinstance(sampling_params, SamplingParams):
            raise TypeError("sampling_params must be a SamplingParams")
        if sampling_params.n != 1 or sampling_params.structured_outputs is not None:
            raise ValueError(
                "Coop requires n=1 and does not support structured outputs"
            )
        # InputProcessor deep-copies params for generation and tokenizer updates.
        sampling_params = replace(sampling_params, skip_clone=False)
        if sampling_params.sampling_type == SamplingType.RANDOM:
            raise ValueError("Coop requires an explicit seed for random sampling")

        slot = self._slots[model_id]
        processor = slot.input_processor
        model_config = processor.model_config
        renderer = processor.renderer
        if renderer.tokenizer is None and (
            sampling_params.stop or sampling_params.bad_words
        ):
            raise ValueError("Stop strings and bad words require a tokenizer")
        native_prompt: str | TokensPrompt
        if isinstance(prompt, str):
            native_prompt = prompt
        else:
            if isinstance(prompt, dict) and prompt.keys() == {"prompt_token_ids"}:
                prompt = prompt["prompt_token_ids"]
            if not isinstance(prompt, list):
                raise TypeError(
                    "Coop prompts must be text or a list of integer token IDs"
                )
            if not 0 < len(prompt) < model_config.max_model_len:
                raise ValueError(
                    "Coop prompt must leave room for at least one output token"
                )
            if any(type(token) is not int for token in prompt):
                raise TypeError("Coop token IDs must be integers")
            native_prompt = TokensPrompt(prompt_token_ids=prompt.copy())

        (rendered,) = renderer.render_cmpl(
            [parse_model_prompt(model_config, native_prompt)]
        )
        request = processor.process_inputs(
            request_id, rendered, sampling_params, supported_tasks=("generate",)
        )
        # All Coop tokens go through the text embedding, including those on
        # multimodal model architectures with a larger tokenizer vocabulary.
        if model_config.is_multimodal_model:
            assert request.prompt_token_ids is not None
            if max(request.prompt_token_ids) >= model_config.get_vocab_size():
                raise VLLMValidationError(
                    "Coop prompt contains a token outside the model vocabulary",
                    parameter="prompt_token_ids",
                )

        params = request.sampling_params
        assert params is not None
        try:
            handle = self._engine.add_request(model_id, request)
        except BaseException as error:
            if not self._engine.slots:
                self._close_after_error(error)
            raise
        internal_id = handle.internal_request_id
        outputs = slot.output_processor
        try:
            outputs.add_request(
                replace(request, request_id=internal_id, external_req_id=request_id),
                rendered.get("prompt"),
                queue=RequestOutputCollector(params.output_kind, internal_id),
            )
        except BaseException:
            outputs.abort_requests([internal_id], internal=True)
            self._engine.abort_requests(model_id, [internal_id])
            raise
        return handle

    def cancel(self, handle: RequestHandle) -> bool:
        """Queue cancellation of a live request, from any thread."""
        return self._engine.cancel(handle)

    def step(self) -> list[CoopOutput]:
        """Advance at most one slot and return newly available outputs."""
        self._engine.check_running()
        try:
            return self._process_step(self._engine.step(), final_only=False)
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

    def _process_step(
        self, step: CoopStepResult, *, final_only: bool
    ) -> list[CoopOutput]:
        outputs = []
        for entry in step.outputs:
            handle = entry.handle
            processor = self._slots[handle.model_id].output_processor
            internal_id = handle.internal_request_id
            collector = processor.request_states[internal_id].queue
            assert collector is not None
            cancelled = entry.output.finish_reason == FinishReason.ABORT
            if cancelled:
                collector.get_nowait()
                processor.abort_requests([internal_id], internal=True)
            else:
                processed = processor.process_outputs([entry.output])
                if processed.reqs_to_abort:
                    self._engine.abort_requests(
                        handle.model_id, processed.reqs_to_abort
                    )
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
                # Nonterminal cumulative outputs can share live token/logprob lists.
                outputs.append(
                    CoopOutput(handle, output if finished else deepcopy(output))
                )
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
