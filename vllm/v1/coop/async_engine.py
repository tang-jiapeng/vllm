# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread
from typing import Any
from uuid import uuid4

from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.engine_core import CoopStepResult
from vllm.v1.coop.entrypoint import (
    CoopOfflineRunner,
    CoopOutput,
    is_unrendered_multimodal_prompt,
    prepare_slot_request,
    render_slot_chat,
)
from vllm.v1.coop.memory import ElasticStats, MemoryLedgerSnapshot
from vllm.v1.coop.slot import RequestHandle
from vllm.v1.coop.telemetry import SpatialStats, StepTelemetry
from vllm.v1.engine import EngineCoreRequest

logger = init_logger(__name__)

_SENTINEL = object()


class CoopQueueFullError(RuntimeError):
    """Raised when `AsyncCoopEngine` command backpressure limit is reached."""


@dataclass
class _StreamState:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[object]


@dataclass
class _AddRequestCmd:
    model_id: str
    request_id: str
    prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput | None
    sampling_params: SamplingParams
    stream: _StreamState
    admit_future: asyncio.Future[RequestHandle]
    prepared_request: EngineCoreRequest | None = None
    prompt_text: str | None = None


@dataclass
class _AbortCmd:
    model_id: str
    internal_ids: list[str]


@dataclass
class _QueryCmd:
    fn: Callable[[CoopOfflineRunner], Any]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[Any]


@dataclass
class _RegisterOutputItem:
    model_id: str
    internal_id: str
    request: EngineCoreRequest
    prompt_text: str | None
    stream: _StreamState


@dataclass
class _StepsOutputItem:
    steps: list[CoopStepResult]


class AsyncCoopEngine:
    """Asyncio frontend driving `CoopOfflineRunner` on one dedicated owner thread."""

    def __init__(
        self,
        config: CoopConfig,
        *,
        max_pending_commands: int = 256,
        max_commands_per_tick: int = 32,
        max_concurrent_renders: int = 32,
    ) -> None:
        self._config = config
        self._model_ids = tuple(slot.model_id for slot in config.slots)
        self._max_pending_commands = max_pending_commands
        self._max_commands_per_tick = max_commands_per_tick
        self._max_concurrent_renders = max_concurrent_renders
        self._state_lock = Lock()
        self._render_cond = Condition(self._state_lock)
        self._accepting = False
        self._active_renders = 0
        self._renderers: dict[str, tuple[Any, Any]] = {}
        self._input_processors: dict[str, Any] = {}
        self._fallback_render_executor: ThreadPoolExecutor | None = None
        self._commands: Queue[_AddRequestCmd | _AbortCmd | _QueryCmd] = Queue()
        self._output_queue: Queue[_RegisterOutputItem | _StepsOutputItem | None] = (
            Queue()
        )
        self._output_thread: Thread | None = None
        self._wakeup = Event()
        self._ready = Event()
        self._stop = Event()
        self._init_error: BaseException | None = None
        self._fatal_error: BaseException | None = None
        self._runner: CoopOfflineRunner | None = None
        self._thread: Thread | None = None
        self._streams: dict[str, _StreamState] = {}

    @property
    def model_ids(self) -> tuple[str, ...]:
        return self._model_ids

    async def start(self) -> None:
        """Initialize all slots on the owner thread and start stepping."""
        if self._stop.is_set():
            raise RuntimeError("AsyncCoopEngine is closed")
        if self._thread is not None:
            return
        self._thread = Thread(
            target=self._owner_loop, name="coop-engine-owner", daemon=False
        )
        self._thread.start()
        await asyncio.to_thread(self._ready.wait)
        if self._init_error is not None:
            await self.aclose()
            raise self._init_error

    async def aclose(self) -> None:
        """Stop the owner thread and release all GPU slots cleanly."""
        self._stop.set()
        self._wakeup.set()
        thread = self._thread
        if thread is not None:
            await asyncio.to_thread(thread.join)
            self._thread = None

    async def __aenter__(self) -> AsyncCoopEngine:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.aclose()

    def _enqueue(self, cmd: _AddRequestCmd | _AbortCmd | _QueryCmd) -> None:
        with self._state_lock:
            if not self._accepting:
                if self._fatal_error is not None:
                    raise RuntimeError(
                        "AsyncCoopEngine has failed"
                    ) from self._fatal_error
                if self._stop.is_set():
                    raise RuntimeError("AsyncCoopEngine is closed")
                raise RuntimeError("AsyncCoopEngine is not started")
            if (
                not isinstance(cmd, _AbortCmd)
                and self._commands.qsize() >= self._max_pending_commands
            ):
                raise CoopQueueFullError("AsyncCoopEngine command queue is full")
            self._commands.put(cmd)
        self._wakeup.set()

    async def _run_query(self, fn: Callable[[CoopOfflineRunner], Any]) -> Any:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._enqueue(_QueryCmd(fn=fn, loop=loop, future=future))
        return await future

    async def memory_ledger(self) -> MemoryLedgerSnapshot:
        """Return the current KV cache budget and per-slot physical charges."""
        return await self._run_query(lambda r: r.memory_ledger())

    async def elastic_stats(self) -> ElasticStats:
        """Return completed elastic cache maintenance statistics."""
        return await self._run_query(lambda r: r.elastic_stats())

    async def spatial_stats(self) -> SpatialStats:
        """Return profiling-gated spatial co-execution state and counters."""
        return await self._run_query(lambda r: r.spatial_stats())

    async def drain_telemetry(self, *, wait: bool = False) -> list[StepTelemetry]:
        """Return completed GPU step timings in submission order."""
        return await self._run_query(lambda r: r.drain_telemetry(wait=wait))

    def _release_render(self) -> None:
        with self._state_lock:
            self._active_renders -= 1
            if self._active_renders == 0:
                self._render_cond.notify_all()

    async def render_chat(
        self,
        model_id: str,
        messages: list[Any],
        *,
        add_generation_prompt: bool = True,
    ) -> str | EngineInput:
        """Render text or multimodal chat messages off the owner thread."""
        with self._state_lock:
            if not self._accepting:
                if self._fatal_error is not None:
                    raise RuntimeError(
                        "AsyncCoopEngine has failed"
                    ) from self._fatal_error
                if self._stop.is_set():
                    raise RuntimeError("AsyncCoopEngine is closed")
                raise RuntimeError("AsyncCoopEngine is not started")
            if model_id not in self._renderers:
                raise KeyError(f"Unknown model_id {model_id!r}")
            if self._active_renders >= self._max_concurrent_renders:
                raise CoopQueueFullError("AsyncCoopEngine render queue is full")
            renderer, model_config = self._renderers[model_id]
            self._active_renders += 1

        has_structured_content = any(
            not isinstance(msg.get("content", ""), str) for msg in messages
        )
        is_mm = (
            getattr(model_config, "supports_multimodal_inputs", False)
            or has_structured_content
        )
        # Prefer native async chat rendering (matches OpenAIServingChat) so
        # base64/media decoding runs asynchronously without blocking the loop.
        if is_mm and hasattr(renderer, "render_chat_async"):
            from vllm.renderers.params import ChatParams

            try:
                _, (eng_input,) = await renderer.render_chat_async(
                    [messages],
                    ChatParams(
                        chat_template_kwargs={
                            "add_generation_prompt": add_generation_prompt
                        }
                    ),
                )
                return eng_input
            finally:
                self._release_render()

        # Reuse native per-renderer executors so MM cache mutations remain
        # serialized on `_mm_executor` and thread lifetime is bound strictly.
        executor = getattr(renderer, "_mm_executor" if is_mm else "_executor", None)
        if executor is None:
            with self._state_lock:
                if self._fallback_render_executor is None:
                    self._fallback_render_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="coop-render"
                    )
                executor = self._fallback_render_executor

        try:
            fut: ConcurrentFuture[str | EngineInput] = executor.submit(
                render_slot_chat,
                renderer,
                model_config,
                messages,
                add_generation_prompt=add_generation_prompt,
            )
        except BaseException:
            self._release_render()
            raise
        fut.add_done_callback(lambda _f: self._release_render())
        try:
            return await asyncio.wrap_future(fut)
        except asyncio.CancelledError:
            fut.cancel()
            raise

    async def _prepare_request_off_owner(
        self,
        model_id: str,
        req_id: str,
        prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
        sampling_params: SamplingParams,
    ) -> tuple[EngineCoreRequest, str | None] | None:
        with self._state_lock:
            if not self._accepting:
                if self._fatal_error is not None:
                    raise RuntimeError(
                        "AsyncCoopEngine has failed"
                    ) from self._fatal_error
                if self._stop.is_set():
                    raise RuntimeError("AsyncCoopEngine is closed")
                raise RuntimeError("AsyncCoopEngine is not started")
            processor = self._input_processors.get(model_id)
            if processor is None:
                return None
            if self._active_renders >= self._max_concurrent_renders:
                raise CoopQueueFullError("AsyncCoopEngine render queue is full")
            renderer = processor.renderer
            self._active_renders += 1

        is_mm = is_unrendered_multimodal_prompt(prompt)
        executor = getattr(renderer, "_mm_executor" if is_mm else "_executor", None)
        if executor is None:
            with self._state_lock:
                if self._fallback_render_executor is None:
                    self._fallback_render_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="coop-render"
                    )
                executor = self._fallback_render_executor

        try:
            fut: ConcurrentFuture[tuple[EngineCoreRequest, str | None]] = (
                executor.submit(
                    prepare_slot_request,
                    processor,
                    req_id,
                    prompt,
                    sampling_params,
                )
            )
        except BaseException:
            self._release_render()
            raise
        fut.add_done_callback(lambda _f: self._release_render())
        try:
            return await asyncio.wrap_future(fut)
        except asyncio.CancelledError:
            fut.cancel()
            raise

    async def generate(
        self,
        model_id: str,
        prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
        sampling_params: SamplingParams,
        *,
        request_id: str | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        """Stream `RequestOutput` updates for one request on `model_id`."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        admit_future: asyncio.Future[RequestHandle] = loop.create_future()
        req_id = request_id or uuid4().hex
        prepared = await self._prepare_request_off_owner(
            model_id, req_id, prompt, sampling_params
        )
        self._enqueue(
            _AddRequestCmd(
                model_id=model_id,
                request_id=req_id,
                prompt=None if prepared is not None else prompt,
                sampling_params=sampling_params,
                stream=_StreamState(loop=loop, queue=queue),
                admit_future=admit_future,
                prepared_request=prepared[0] if prepared is not None else None,
                prompt_text=prepared[1] if prepared is not None else None,
            )
        )
        handle: RequestHandle | None = None
        finished = False
        try:
            handle = await admit_future
            while True:
                item = await queue.get()
                if item is _SENTINEL:
                    break
                if isinstance(item, BaseException):
                    raise item
                assert isinstance(item, RequestOutput)
                if item.finished:
                    finished = True
                yield item
                if finished:
                    break
        finally:
            if not finished:
                if (
                    handle is None
                    and admit_future.done()
                    and not admit_future.cancelled()
                ):
                    with suppress(BaseException):
                        handle = admit_future.result()
                runner = self._runner
                if (
                    handle is not None
                    and runner is not None
                    and not self._stop.is_set()
                ):
                    runner.cancel(handle)
                    self._wakeup.set()

    def _output_loop(self, runner: CoopOfflineRunner) -> None:
        while (item := self._output_queue.get()) is not None:
            try:
                if isinstance(item, _RegisterOutputItem):
                    try:
                        runner.register_output_request(
                            item.model_id,
                            item.internal_id,
                            item.request,
                            item.prompt_text,
                        )
                    except BaseException as err:
                        with suppress(RuntimeError):
                            self._enqueue(_AbortCmd(item.model_id, [item.internal_id]))
                        item.stream.loop.call_soon_threadsafe(
                            item.stream.queue.put_nowait, err
                        )
                        continue
                    self._streams[item.internal_id] = item.stream
                else:
                    for step in item.steps:
                        outputs, aborts = runner.process_raw_step(
                            step, final_only=False
                        )
                        for model_id, req_ids in aborts:
                            with suppress(RuntimeError):
                                self._enqueue(_AbortCmd(model_id, req_ids))
                        if outputs:
                            self._dispatch_outputs(outputs)
            except BaseException as error:
                logger.exception("AsyncCoopEngine output processor failed")
                with self._state_lock:
                    if self._fatal_error is None:
                        self._fatal_error = error
                    self._accepting = False
                self._stop.set()
                self._wakeup.set()
                break

    def _owner_loop(self) -> None:
        runner: CoopOfflineRunner | None = None
        owned_renderers: list[Any] = []
        try:
            runner = CoopOfflineRunner(self._config, own_renderers=False)
            runner.set_wakeup_event(self._wakeup)
            owned_renderers = list(runner._external_renderers)
            self._runner = runner
            renderers = {
                mid: (slot.input_processor.renderer, slot.input_processor.model_config)
                for mid, slot in runner._slots.items()
            }
            input_processors = {
                mid: slot.input_processor for mid, slot in runner._slots.items()
            }
            self._output_thread = Thread(
                target=self._output_loop,
                args=(runner,),
                name="coop-output-detok",
                daemon=True,
            )
            self._output_thread.start()
            with self._state_lock:
                self._renderers = renderers
                self._input_processors = input_processors
                self._accepting = True
        except BaseException as error:
            self._init_error = error
            self._runner = None
            if self._output_thread is not None and self._output_thread.is_alive():
                self._output_queue.put(None)
                self._output_thread.join(timeout=5.0)
            self._output_thread = None
            if runner is not None:
                with suppress(Exception):
                    runner.close()
            for renderer in reversed(owned_renderers):
                with suppress(Exception):
                    renderer.shutdown()
            self._ready.set()
            return

        self._ready.set()
        loop_error: BaseException | None = None
        try:
            while not self._stop.is_set():
                self._wakeup.clear()
                self._drain_commands(runner)
                if runner.has_unfinished_requests():
                    raw_steps = runner.poll_raw_steps()
                    if raw_steps:
                        self._output_queue.put(_StepsOutputItem(raw_steps))
                    elif not self._stop.is_set() and self._commands.empty():
                        # Woken immediately by per-slot copy_event waiters or new
                        # commands; use 150us non-blocking poll when waiters are
                        # disabled (e.g. ROCm multi-stream spatial mode).
                        wait_s = (
                            0.05
                            if runner.has_event_waiters_for_all_in_flight()
                            else 0.00015
                        )
                        self._wakeup.wait(timeout=wait_s)
                elif not self._stop.is_set() and self._commands.empty():
                    runner.maintain_idle()
                    self._wakeup.wait(timeout=0.05)
        except BaseException as error:
            loop_error = error
            with self._state_lock:
                if self._fatal_error is None:
                    self._fatal_error = error
                self._accepting = False
            logger.exception("AsyncCoopEngine owner loop failed")
        finally:
            with self._state_lock:
                self._accepting = False
                while self._active_renders > 0:
                    self._render_cond.wait()
                self._renderers.clear()
                self._input_processors.clear()
                fallback_exec = self._fallback_render_executor
                self._fallback_render_executor = None
            # Join _output_thread BEFORE touching _streams in _fail_pending so
            # _streams is never accessed concurrently from two threads.
            if self._output_thread is not None:
                self._output_queue.put(None)
                self._output_thread.join(timeout=10.0)
                self._output_thread = None
            if fallback_exec is not None:
                fallback_exec.shutdown(wait=True)
            final_err = (
                loop_error
                or self._fatal_error
                or RuntimeError("AsyncCoopEngine closed")
            )
            self._fail_pending(final_err)
            self._runner = None
            try:
                runner.close()
            except Exception:
                logger.exception("Failed to close CoopOfflineRunner on shutdown")
            for renderer in reversed(owned_renderers):
                try:
                    renderer.shutdown()
                except Exception:
                    logger.exception("Failed to shut down Coop renderer on shutdown")

    def _drain_commands(self, runner: CoopOfflineRunner) -> None:
        for _ in range(self._max_commands_per_tick):
            try:
                cmd = self._commands.get_nowait()
            except Empty:
                return
            if isinstance(cmd, _AbortCmd):
                with suppress(Exception):
                    runner.abort_requests(cmd.model_id, cmd.internal_ids)
            elif isinstance(cmd, _AddRequestCmd):
                try:
                    if cmd.prepared_request is not None:
                        req = cmd.prepared_request
                        prompt_text = cmd.prompt_text
                    else:
                        assert cmd.prompt is not None
                        req, prompt_text = prepare_slot_request(
                            runner._slots[cmd.model_id].input_processor,
                            cmd.request_id,
                            cmd.prompt,
                            cmd.sampling_params,
                        )
                    handle = runner.add_prepared_request(
                        cmd.model_id,
                        req,
                        prompt_text,
                        register_output=False,
                    )
                except BaseException as error:
                    cmd.stream.loop.call_soon_threadsafe(
                        _set_future_exception, cmd.admit_future, error
                    )
                else:
                    # Enqueue output registration BEFORE any GPU step for this
                    # request can emit raw outputs (strict FIFO on _output_queue).
                    self._output_queue.put(
                        _RegisterOutputItem(
                            model_id=cmd.model_id,
                            internal_id=handle.internal_request_id,
                            request=req,
                            prompt_text=prompt_text,
                            stream=cmd.stream,
                        )
                    )
                    cmd.stream.loop.call_soon_threadsafe(
                        _resolve_admit,
                        cmd.admit_future,
                        handle,
                        runner,
                        self._wakeup,
                    )
            else:
                try:
                    value = cmd.fn(runner)
                except BaseException as error:
                    cmd.loop.call_soon_threadsafe(
                        _set_future_exception, cmd.future, error
                    )
                else:
                    cmd.loop.call_soon_threadsafe(_set_future_result, cmd.future, value)

    def _dispatch_outputs(self, outputs: list[CoopOutput]) -> None:
        for item in outputs:
            internal_id = item.handle.internal_request_id
            state = self._streams.get(internal_id)
            if state is None:
                continue
            if item.cancelled:
                self._streams.pop(internal_id, None)
                state.loop.call_soon_threadsafe(state.queue.put_nowait, _SENTINEL)
                continue
            if item.output.finished:
                self._streams.pop(internal_id, None)
            state.loop.call_soon_threadsafe(state.queue.put_nowait, item.output)

    def _fail_pending(self, error: BaseException) -> None:
        while True:
            try:
                cmd = self._commands.get_nowait()
            except Empty:
                break
            if isinstance(cmd, _AbortCmd):
                continue
            if isinstance(cmd, _AddRequestCmd):
                cmd.stream.loop.call_soon_threadsafe(
                    _set_future_exception, cmd.admit_future, error
                )
            else:
                cmd.loop.call_soon_threadsafe(_set_future_exception, cmd.future, error)
        while True:
            try:
                out_item = self._output_queue.get_nowait()
            except Empty:
                break
            if isinstance(out_item, _RegisterOutputItem):
                out_item.stream.loop.call_soon_threadsafe(
                    out_item.stream.queue.put_nowait, error
                )
        for state in list(self._streams.values()):
            state.loop.call_soon_threadsafe(state.queue.put_nowait, error)
        self._streams.clear()
        self._streams.clear()


def _resolve_admit(
    future: asyncio.Future[RequestHandle],
    handle: RequestHandle,
    runner: CoopOfflineRunner,
    wakeup: Event,
) -> None:
    if not future.done():
        future.set_result(handle)
    else:
        runner.cancel(handle)
        wakeup.set()


def _set_future_result(future: asyncio.Future[Any], value: Any) -> None:
    if not future.done():
        future.set_result(value)


def _set_future_exception(future: asyncio.Future[Any], error: BaseException) -> None:
    if not future.done():
        future.set_exception(error)
