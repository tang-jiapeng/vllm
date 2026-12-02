# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.v1.coop.telemetry import AsyncStepTimer, StepTelemetry

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _FakeEvent:
    def __init__(self, *, ready: bool = True, elapsed: float = 3.5) -> None:
        self.ready = ready
        self.elapsed = elapsed
        self.synchronized = False

    def record(self) -> None:
        pass

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synchronized = True
        self.ready = True

    def elapsed_time(self, other: "_FakeEvent") -> float:
        return other.elapsed


def _make_step(step_id: int, tokens: int = 1, *, pipelined: bool = False):
    return StepTelemetry(
        step_id=step_id,
        model_id="a",
        slot_generation=0,
        num_scheduled_tokens=tokens,
        num_decode_reqs=tokens,
        num_prefill_tokens=0,
        num_cleaned_requests=0,
        cpu_schedule_ms=0.5,
        pipelined=pipelined,
    )


def test_async_step_timer_records_graph_stats_and_harvests_in_order(monkeypatch):
    events = [
        _FakeEvent(ready=True, elapsed=0.0),
        _FakeEvent(ready=False, elapsed=4.2),
        _FakeEvent(ready=True, elapsed=0.0),
        _FakeEvent(ready=True, elapsed=1.8),
    ]
    it = iter(events)
    monkeypatch.setattr(torch, "Event", lambda **kwargs: next(it))

    timer = AsyncStepTimer(torch.device("cpu"))
    with timer.measure(_make_step(0, pipelined=True)) as set_stats:
        set_stats(
            CUDAGraphStat(
                num_unpadded_tokens=1,
                num_padded_tokens=2,
                num_paddings=1,
                runtime_mode="FULL",
            )
        )
    with timer.measure(_make_step(1)) as set_stats:
        set_stats(
            CUDAGraphStat(
                num_unpadded_tokens=1,
                num_padded_tokens=1,
                num_paddings=0,
                runtime_mode="NONE",
            )
        )

    # First step's end event is not ready yet, so FIFO harvest stops.
    assert timer.harvest_ready() == []

    # Waiting synchronizes the latest end event and drains completed steps.
    events[1].ready = True
    ready = timer.harvest_ready(wait=True)
    assert events[3].synchronized is True
    assert len(ready) == 2
    assert ready[0].exec_mode == "full"
    assert ready[0].num_padded_tokens == 2
    assert ready[0].gpu_ms == 4.2
    assert ready[0].pipelined is True
    assert ready[1].exec_mode == "eager"
    assert ready[1].gpu_ms == 1.8


def test_async_step_timer_skips_gpu_events_for_zero_token_steps(monkeypatch):
    def fail_event(**kwargs):
        raise AssertionError("Zero-token cleanup step must not allocate GPU events")

    monkeypatch.setattr(torch, "Event", fail_event)
    timer = AsyncStepTimer(torch.device("cpu"))
    with timer.measure(_make_step(0, tokens=0)):
        pass

    (record,) = timer.harvest_ready()
    assert record.gpu_ms is None
    assert record.exec_mode == "eager"


def test_async_step_timer_bounds_pending_records(monkeypatch):
    monkeypatch.setattr(torch, "Event", lambda **kwargs: _FakeEvent(ready=True))
    timer = AsyncStepTimer(torch.device("cpu"), max_pending_steps=2)
    for idx in range(4):
        with timer.measure(_make_step(idx)):
            pass

    ready = timer.harvest_ready()
    assert [r.step_id for r in ready] == [2, 3]


def test_async_step_timer_polls_completed_gpu_ms_out_of_order(monkeypatch):
    events = [
        _FakeEvent(ready=True, elapsed=50.0),
        _FakeEvent(ready=False, elapsed=50.0),
        _FakeEvent(ready=True, elapsed=10.0),
        _FakeEvent(ready=True, elapsed=10.0),
    ]
    it = iter(events)
    monkeypatch.setattr(torch, "Event", lambda **kwargs: next(it))
    timer = AsyncStepTimer(torch.device("cpu"))
    with timer.measure(_make_step(0)):
        pass
    with timer.measure(_make_step(1)):
        pass

    # Slow head (step 0) is still pending, so poll_completed_gpu_ms returns step 1.
    polled = timer.poll_completed_gpu_ms()
    assert [(s.step_id, s.gpu_ms) for s in polled] == [(1, 10.0)]
    assert timer.harvest_ready(wait=False) == []
    assert timer.poll_completed_gpu_ms() == []

    events[1].ready = True
    harvested = timer.harvest_ready(wait=False)
    assert [(s.step_id, s.gpu_ms) for s in harvested] == [(0, 50.0), (1, 10.0)]


def test_async_step_timer_o1_poll_and_event_release(monkeypatch):
    query_calls = 0

    class _CountingEvent(_FakeEvent):
        def query(self) -> bool:
            nonlocal query_calls
            query_calls += 1
            return self.ready

    monkeypatch.setattr(torch, "Event", lambda **kwargs: _CountingEvent(ready=True))
    timer = AsyncStepTimer(torch.device("cpu"), max_pending_steps=64)
    for idx in range(200):
        with timer.measure(_make_step(idx)):
            pass
        polled = timer.poll_completed_gpu_ms()
        assert len(polled) == 1
    # Each step's end event was queried exactly once (O(1) per poll, not O(N)).
    assert query_calls == 200
    assert len(timer._unpolled) == 0
    # Events were released immediately upon polling rather than pinned in _pending.
    assert all(entry.start is None and entry.end is None for entry in timer._pending)

    # Even if never polled, _unpolled stays strictly bounded by max_pending_steps.
    for idx in range(200, 400):
        with timer.measure(_make_step(idx)):
            pass
    assert len(timer._unpolled) <= 64


