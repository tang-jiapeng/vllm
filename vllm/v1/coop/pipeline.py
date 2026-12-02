# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Zero-copy intra-process multi-model chaining for Coop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, TypeAlias
from uuid import uuid4

from msgspec.structs import replace

from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import FinishReason

if TYPE_CHECKING:
    from vllm.v1.coop.async_engine import AsyncCoopEngine
    from vllm.v1.coop.entrypoint import CoopOfflineRunner

PromptInput: TypeAlias = str | list[int] | TokensPrompt | TextPrompt | EngineInput


def _default_transform(output: RequestOutput) -> PromptInput:
    # Default handoff passes decoded text so heterogeneous tokenizers stay valid;
    # callers needing raw token ID handoff should provide an explicit transform.
    return output.outputs[0].text


def _is_completed_ok(output: RequestOutput | None) -> bool:
    return (
        output is not None
        and output.finished
        and bool(output.outputs)
        and output.outputs[0].finish_reason != str(FinishReason.ABORT)
    )


@dataclass(frozen=True)
class PipelineStage:
    """One model stage in an intra-process `CoopPipeline`."""

    model_id: str
    sampling_params: SamplingParams
    transform: Callable[[RequestOutput], PromptInput] | None = None


@dataclass(frozen=True)
class StageResult:
    """Terminal output and latency recorded for one executed stage."""

    model_id: str
    request_id: str
    output: RequestOutput
    elapsed_ms: float


@dataclass(frozen=True)
class PipelineResult:
    """Per-stage outputs and total latency for a completed pipeline run."""

    stages: tuple[StageResult, ...]
    total_elapsed_ms: float

    @property
    def final_output(self) -> RequestOutput:
        return self.stages[-1].output


class CoopPipeline:
    """Execute sequential multi-model stages in-process without IPC."""

    def __init__(self, stages: Sequence[PipelineStage]) -> None:
        if not stages:
            raise ValueError("CoopPipeline requires at least one stage")
        self.stages: tuple[PipelineStage, ...] = tuple(stages)

    def run(
        self,
        runner: CoopOfflineRunner,
        initial_prompt: PromptInput,
        *,
        request_prefix: str | None = None,
    ) -> PipelineResult:
        """Execute all stages synchronously on an idle `CoopOfflineRunner`."""
        if runner.has_unfinished_requests():
            raise ValueError(
                "CoopPipeline.run() requires an idle CoopOfflineRunner; use "
                "arun() with AsyncCoopEngine for concurrent workloads"
            )
        prefix = request_prefix or f"pipe-{uuid4().hex[:8]}"
        t0 = monotonic()
        prompt: PromptInput = initial_prompt
        results: list[StageResult] = []
        for idx, stage in enumerate(self.stages):
            stage_start = monotonic()
            req_id = f"{prefix}-s{idx}"
            # Force FINAL_ONLY so DELTA stages never truncate handoff text.
            stage_params = replace(
                stage.sampling_params,
                output_kind=RequestOutputKind.FINAL_ONLY,
                skip_clone=False,
            )
            handle = runner.add_request(stage.model_id, req_id, prompt, stage_params)
            terminal: RequestOutput | None = None
            while terminal is None:
                for item in runner.step():
                    if item.handle == handle and (
                        item.output.finished or item.cancelled
                    ):
                        terminal = item.output
                        break
                if terminal is None and not runner.has_unfinished_requests():
                    break
            if not _is_completed_ok(terminal):
                raise RuntimeError(
                    f"CoopPipeline stage {idx} ({stage.model_id!r}) did not "
                    "complete normally"
                )
            assert terminal is not None
            results.append(
                StageResult(
                    model_id=stage.model_id,
                    request_id=req_id,
                    output=terminal,
                    elapsed_ms=(monotonic() - stage_start) * 1_000,
                )
            )
            if idx + 1 < len(self.stages):
                fn = stage.transform or _default_transform
                prompt = fn(terminal)
        return PipelineResult(
            stages=tuple(results),
            total_elapsed_ms=(monotonic() - t0) * 1_000,
        )

    async def arun(
        self,
        engine: AsyncCoopEngine,
        initial_prompt: PromptInput,
        *,
        request_prefix: str | None = None,
    ) -> PipelineResult:
        """Execute all stages asynchronously on `AsyncCoopEngine`."""
        prefix = request_prefix or f"pipe-{uuid4().hex[:8]}"
        t0 = monotonic()
        prompt: PromptInput = initial_prompt
        results: list[StageResult] = []
        for idx, stage in enumerate(self.stages):
            stage_start = monotonic()
            req_id = f"{prefix}-s{idx}"
            stage_params = replace(
                stage.sampling_params,
                output_kind=RequestOutputKind.FINAL_ONLY,
                skip_clone=False,
            )
            terminal: RequestOutput | None = None
            async for out in engine.generate(
                stage.model_id, prompt, stage_params, request_id=req_id
            ):
                terminal = out
            if not _is_completed_ok(terminal):
                raise RuntimeError(
                    f"CoopPipeline stage {idx} ({stage.model_id!r}) was "
                    "cancelled or did not finish"
                )
            assert terminal is not None
            results.append(
                StageResult(
                    model_id=stage.model_id,
                    request_id=req_id,
                    output=terminal,
                    elapsed_ms=(monotonic() - stage_start) * 1_000,
                )
            )
            if idx + 1 < len(self.stages):
                fn = stage.transform or _default_transform
                prompt = fn(terminal)
        return PipelineResult(
            stages=tuple(results),
            total_elapsed_ms=(monotonic() - t0) * 1_000,
        )
