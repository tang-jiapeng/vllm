# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import monotonic

import torch

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class SpatialStats:
    """Profiling-gated multi-stream spatial co-execution state and counters."""

    configured_mode: str = "off"
    enabled: bool = False
    graph_pool_mode: str = "shared"
    probe_serial_ms: float | None = None
    probe_concurrent_ms: float | None = None
    probe_speedup: float | None = None
    overlapped_steps: int = 0
    serialized_steps: int = 0
    out_of_order_completions: int = 0


@dataclass(frozen=True)
class StepTelemetry:
    """A scheduled step with host timings and optional completed GPU timing.

    `num_padded_tokens` is the total after padding, when reported by the runner.
    """

    step_id: int
    model_id: str
    slot_generation: int
    num_scheduled_tokens: int
    num_decode_reqs: int
    num_prefill_tokens: int
    num_cleaned_requests: int
    cpu_schedule_ms: float
    cpu_dispatch_ms: float = 0.0
    submitted_monotonic: float = 0.0
    gpu_ms: float | None = None
    completed_monotonic: float | None = None
    exec_mode: str = "eager"
    num_padded_tokens: int = 0
    pipelined: bool = False


@dataclass
class _PendingTiming:
    step: StepTelemetry
    start: torch.Event | None
    end: torch.Event | None
    polled: bool = False


class AsyncStepTimer:
    """Measure dispatches on one stream and retain the latest pending steps."""

    def __init__(self, device: torch.device, max_pending_steps: int = 1024) -> None:
        self._device = device
        self._pending: deque[_PendingTiming] = deque(maxlen=max_pending_steps)

    def _record_event(self) -> torch.Event | None:
        try:
            event = torch.Event(device=self._device, enable_timing=True)
            event.record()
            return event
        except RuntimeError as error:
            logger.warning_once(
                "Dropping a Coop GPU timing: %s", str(error), scope="process"
            )
            return None

    @contextmanager
    def measure(
        self, step: StepTelemetry
    ) -> Iterator[Callable[[CUDAGraphStat | None], None]]:
        """Time the dispatch and accept its runtime Graph stats before harvest."""
        stats = None

        def set_graph_stats(result: CUDAGraphStat | None) -> None:
            nonlocal stats
            stats = result

        submitted = monotonic()
        start = self._record_event() if step.num_scheduled_tokens else None
        yield set_graph_stats
        end = self._record_event() if start is not None else None
        dispatch_ms = (monotonic() - submitted) * 1_000
        exec_mode = step.exec_mode
        padded_tokens = step.num_padded_tokens
        if stats is not None:
            mode = stats.runtime_mode.lower()
            exec_mode = "eager" if mode == "none" else mode
            padded_tokens = stats.num_padded_tokens
        step = replace(
            step,
            submitted_monotonic=submitted,
            cpu_dispatch_ms=dispatch_ms,
            exec_mode=exec_mode,
            num_padded_tokens=padded_tokens,
        )
        self._pending.append(_PendingTiming(step, start, end))

    def poll_completed_gpu_ms(self) -> list[StepTelemetry]:
        """Return newly finished GPU timings out-of-order for EWMA updates.

        Does not remove entries from `_pending`, preserving strict submission
        order for `harvest_ready()`.
        """
        completed: list[StepTelemetry] = []
        for entry in self._pending:
            if entry.polled:
                continue
            if entry.start is not None and entry.end is not None:
                try:
                    if not entry.end.query():
                        continue
                    entry.step = replace(
                        entry.step,
                        gpu_ms=entry.start.elapsed_time(entry.end),
                        completed_monotonic=monotonic(),
                    )
                    entry.polled = True
                    completed.append(entry.step)
                except RuntimeError as error:
                    logger.warning_once(
                        "Dropping a Coop GPU timing: %s", str(error), scope="process"
                    )
                    entry.polled = True
            else:
                entry.polled = True
        return completed

    def harvest_ready(self, *, wait: bool = False) -> list[StepTelemetry]:
        """Return completed records in submission order.

        Args:
            wait: When True, wait for the latest pending stream event before
                harvesting so all buffered timings are returned.

        """
        if wait:
            seen: set[str] = set()
            for entry in reversed(self._pending):
                if entry.end is not None and entry.step.model_id not in seen:
                    seen.add(entry.step.model_id)
                    try:
                        entry.end.synchronize()
                    except RuntimeError as error:
                        logger.warning_once(
                            "Dropping a Coop GPU timing: %s",
                            str(error),
                            scope="process",
                        )

        ready = []
        while self._pending:
            entry = self._pending[0]
            step = entry.step
            if (
                step.gpu_ms is None
                and entry.start is not None
                and entry.end is not None
            ):
                try:
                    if not entry.end.query():
                        break
                    step = replace(
                        step,
                        gpu_ms=entry.start.elapsed_time(entry.end),
                        completed_monotonic=monotonic(),
                    )
                except RuntimeError as error:
                    logger.warning_once(
                        "Dropping a Coop GPU timing: %s", str(error), scope="process"
                    )
            ready.append(step)
            self._pending.popleft()
        return ready

    def clear(self) -> None:
        """Release pending timing records."""
        self._pending.clear()
