# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Zero-copy intra-process multi-model chaining for Coop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, TypeAlias
from uuid import uuid4

from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams

if TYPE_CHECKING:
    from vllm.v1.coop.async_engine import AsyncCoopEngine
    from vllm.v1.coop.entrypoint import CoopOfflineRunner

PromptInput: TypeAlias = str | list[int] | TokensPrompt | TextPrompt | EngineInput


def _default_transform(output: RequestOutput) -> PromptInput:
    choice = output.outputs[0]
    if choice.text:
        return choice.text
    return list(choice.token_ids)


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
        """Execute all stages synchronously on `CoopOfflineRunner`."""
        prefix = request_prefix or f"pipe-{uuid4().hex[:8]}"
        t0 = monotonic()
        prompt: PromptInput = initial_prompt
        results: list[StageResult] = []
        for idx, stage in enumerate(self.stages):
            stage_start = monotonic()
            req_id = f"{prefix}-s{idx}"
            handle = runner.add_request(
                stage.model_id, req_id, prompt, stage.sampling_params
            )
            terminal: RequestOutput | None = None
            while terminal is None:
                for item in runner.step():
                    if item.handle == handle and (
                        item.output.finished or item.cancelled
                    ):
                        terminal = item.output
                        break
                if terminal is None and not runner.has_unfinished_requests():
                    raise RuntimeError(
                        f"CoopPipeline stage {idx} ({stage.model_id!r}) ended "
                        "without a terminal output"
                    )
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
            terminal: RequestOutput | None = None
            async for out in engine.generate(
                stage.model_id, prompt, stage.sampling_params, request_id=req_id
            ):
                terminal = out
            if terminal is None:
                raise RuntimeError(
                    f"CoopPipeline stage {idx} ({stage.model_id!r}) was cancelled"
                )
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
