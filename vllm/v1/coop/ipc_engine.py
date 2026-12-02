# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional 2-process Coop engine separating HTTP/MM/Detok from GPU EngineCore.

Regardless of the number of co-resident models `N`, this runs exactly 2 OS
processes:
  - Process 1 (Frontend / APIServer): FastAPI/Uvicorn, async multimodal
    rendering (`render_chat_async`), `InputProcessor`, and `OutputProcessor`
    (detokenization), with zero GPU context initialization.
  - Process 2 (`CoopEngineCoreProc`): Sole GPU context owner hosting all `N`
    models, shared VMM KV cache pool, per-slot Graph pools, `AsyncScheduler`,
    and per-slot completion waiters -- completely isolated from frontend GIL.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import shutil
import tempfile
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import copy
from dataclasses import replace as dataclass_replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any
from uuid import uuid4

import msgspec
import numpy as np
import zmq
import zmq.asyncio
from msgspec.structs import replace

from vllm.exceptions import VLLMValidationError
from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
from vllm.outputs import RequestOutput
from vllm.renderers import renderer_from_config
from vllm.renderers.params import ChatParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.utils.torch_utils import set_torch_threads_for_runtime
from vllm.v1.coop.async_engine import CoopQueueFullError
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.engine_core import CoopEngineCore
from vllm.v1.coop.entrypoint import (
    clone_completion_output,
    is_unrendered_multimodal_prompt,
    prepare_slot_request,
    render_slot_chat,
)
from vllm.v1.coop.memory import ElasticStats, MemoryLedgerSnapshot
from vllm.v1.coop.slot import RequestHandle
from vllm.v1.coop.telemetry import SpatialStats, StepTelemetry
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

logger = init_logger(__name__)

_SENTINEL = object()


class _AddCmd(msgspec.Struct, tag=True):
    tag: str
    model_id: str
    request: EngineCoreRequest


class _CancelCmd(msgspec.Struct, tag=True):
    handle: RequestHandle


class _AbortCmd(msgspec.Struct, tag=True):
    model_id: str
    internal_ids: list[str]


class _QueryCmd(msgspec.Struct, tag=True):
    qid: str
    name: str
    wait: bool = False


class _StopCmd(msgspec.Struct, tag=True):
    pass


_IPCCommand = _AddCmd | _CancelCmd | _AbortCmd | _QueryCmd | _StopCmd


class _ReadyEvent(msgspec.Struct, tag=True):
    pass


class _InitErrorEvent(msgspec.Struct, tag=True):
    error_kind: str
    message: str


class _AdmittedEvent(msgspec.Struct, tag=True):
    tag: str
    handle: RequestHandle | None = None
    error_kind: str | None = None
    error_message: str | None = None


class _StepsEvent(msgspec.Struct, tag=True):
    entries: list[tuple[RequestHandle, EngineCoreOutput]]


class _LedgerQueryResult(msgspec.Struct, tag=True):
    qid: str
    value: MemoryLedgerSnapshot


class _ElasticQueryResult(msgspec.Struct, tag=True):
    qid: str
    value: ElasticStats


class _SpatialQueryResult(msgspec.Struct, tag=True):
    qid: str
    value: SpatialStats


class _TelemetryQueryResult(msgspec.Struct, tag=True):
    qid: str
    value: list[StepTelemetry]


class _ErrorQueryResult(msgspec.Struct, tag=True):
    qid: str
    error_kind: str
    message: str


class _FatalEvent(msgspec.Struct, tag=True):
    message: str


_IPCEvent = (
    _ReadyEvent
    | _InitErrorEvent
    | _AdmittedEvent
    | _StepsEvent
    | _LedgerQueryResult
    | _ElasticQueryResult
    | _SpatialQueryResult
    | _TelemetryQueryResult
    | _ErrorQueryResult
    | _FatalEvent
)


def _error_kind(err: BaseException) -> str:
    if isinstance(err, VLLMValidationError):
        return "validation"
    if isinstance(err, ValueError):
        return "value"
    return "runtime"


def _rebuild_error(kind: str | None, message: str | None) -> BaseException:
    msg = message or "Coop IPC error"
    if kind == "validation":
        return VLLMValidationError(msg)
    if kind == "value":
        return ValueError(msg)
    return RuntimeError(msg)


def _coop_engine_core_proc(
    config_path: str, cmd_addr: str, out_addr: str
) -> None:
    """Dedicated GPU child process running `CoopEngineCore` over ZMQ IPC."""
    from vllm.v1.coop.serving import (
        _configure_rocm_hw_queues_from_file,
        load_coop_config,
    )

    # Raise GPU_MAX_HW_QUEUES before load_coop_config / HIP context init.
    _configure_rocm_hw_queues_from_file(config_path)

    ctx = zmq.Context()
    cmd_sock = ctx.socket(zmq.PULL)
    out_sock = ctx.socket(zmq.PUSH)
    cmd_sock.connect(cmd_addr)
    out_sock.connect(out_addr)

    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder(_IPCCommand)

    stop_ev = Event()
    wakeup = Event()
    cmd_q: Queue[_IPCCommand] = Queue()

    def _send(event: _IPCEvent) -> None:
        out_sock.send_multipart(encoder.encode(event), copy=False)

    def _cmd_reader() -> None:
        poller = zmq.Poller()
        poller.register(cmd_sock, zmq.POLLIN)
        while not stop_ev.is_set():
            events = dict(poller.poll(timeout=50))
            if cmd_sock in events:
                try:
                    frames = cmd_sock.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    continue
                except Exception:
                    break
                msg = decoder.decode(frames)
                cmd_q.put(msg)
                wakeup.set()
                if isinstance(msg, _StopCmd):
                    break

    engine: CoopEngineCore | None = None
    reader = Thread(target=_cmd_reader, name="coop-ipc-cmd-reader", daemon=True)
    try:
        config = load_coop_config(config_path)
        engine = CoopEngineCore(config)
        engine.set_wakeup_event(wakeup)
        reader.start()
        _send(_ReadyEvent())
    except BaseException as error:
        logger.exception("Coop IPC EngineCore failed to initialize")
        with suppress(Exception):
            _send(
                _InitErrorEvent(
                    _error_kind(error), f"{type(error).__name__}: {error}"
                )
            )
        stop_ev.set()
        if engine is not None:
            with suppress(Exception):
                engine.close()
        cmd_sock.close(linger=0)
        # Allow libzmq I/O thread time to flush _InitErrorEvent before exiting.
        out_sock.close(linger=1000)
        ctx.term()
        return

    sent_fatal = False
    try:
        while not stop_ev.is_set():
            wakeup.clear()
            for _ in range(64):
                try:
                    msg = cmd_q.get_nowait()
                except Empty:
                    break
                if isinstance(msg, _StopCmd):
                    stop_ev.set()
                    break
                if isinstance(msg, _AddCmd):
                    try:
                        handle = engine.add_request(msg.model_id, msg.request)
                        _send(_AdmittedEvent(tag=msg.tag, handle=handle))
                    except BaseException as err:
                        err_msg = f"{type(err).__name__}: {err}"
                        _send(
                            _AdmittedEvent(
                                tag=msg.tag,
                                error_kind=_error_kind(err),
                                error_message=err_msg,
                            )
                        )
                        if engine.failed:
                            _send(_FatalEvent(err_msg))
                            sent_fatal = True
                            stop_ev.set()
                            break
                elif isinstance(msg, _CancelCmd):
                    engine.cancel(msg.handle)
                elif isinstance(msg, _AbortCmd):
                    with suppress(Exception):
                        engine.abort_requests(msg.model_id, msg.internal_ids)
                elif isinstance(msg, _QueryCmd):
                    try:
                        if msg.name == "memory_ledger":
                            snap = engine.memory_ledger()
                            wire_snap = dataclass_replace(
                                snap, slot_bytes=dict(snap.slot_bytes)
                            )
                            _send(_LedgerQueryResult(msg.qid, wire_snap))
                        elif msg.name == "elastic_stats":
                            _send(_ElasticQueryResult(msg.qid, engine.elastic_stats()))
                        elif msg.name == "spatial_stats":
                            _send(_SpatialQueryResult(msg.qid, engine.spatial_stats()))
                        elif msg.name == "drain_telemetry":
                            _send(
                                _TelemetryQueryResult(
                                    msg.qid, engine.drain_telemetry(wait=msg.wait)
                                )
                            )
                        else:
                            raise ValueError(f"Unknown Coop IPC query {msg.name!r}")
                    except BaseException as err:
                        err_msg = f"{type(err).__name__}: {err}"
                        _send(_ErrorQueryResult(msg.qid, _error_kind(err), err_msg))
            if stop_ev.is_set():
                break
            if engine.has_unfinished_requests():
                steps = engine.poll_steps()
                entries = [
                    (entry.handle, entry.output)
                    for step in steps
                    for entry in step.outputs
                ]
                if entries:
                    _send(_StepsEvent(entries=entries))
                elif cmd_q.empty():
                    wait_s = (
                        0.05
                        if engine.has_event_waiters_for_all_in_flight()
                        else 0.00015
                    )
                    wakeup.wait(timeout=wait_s)
            elif cmd_q.empty():
                engine.maintain_idle()
                wakeup.wait(timeout=0.05)
    except BaseException as error:
        logger.exception("Coop IPC EngineCore loop failed")
        with suppress(Exception):
            _send(_FatalEvent(f"{type(error).__name__}: {error}"))
            sent_fatal = True
    finally:
        stop_ev.set()
        reader.join(timeout=2.0)
        with suppress(Exception):
            engine.close()
        cmd_sock.close(linger=0)
        out_sock.close(linger=1000 if sent_fatal else 0)
        ctx.term()


class IPCAsyncCoopEngine:
    """2-process Coop engine with identical async API to `AsyncCoopEngine`."""

    def __init__(
        self,
        config_path: str | Path,
        config: CoopConfig,
        *,
        max_pending_commands: int = 256,
        max_concurrent_renders: int = 32,
    ) -> None:
        self._config_path = str(Path(config_path).resolve())
        self._config = config
        self._model_ids = tuple(slot.model_id for slot in config.slots)
        self._max_pending_commands = max_pending_commands
        self._max_concurrent_renders = max_concurrent_renders
        self._active_renders = 0
        self._ipc_dir: str | None = None
        self._zmq_ctx: zmq.asyncio.Context | None = None
        self._cmd_sock: zmq.asyncio.Socket | None = None
        self._out_sock: zmq.asyncio.Socket | None = None
        self._encoder = MsgpackEncoder()
        self._decoder = MsgpackDecoder(_IPCEvent)
        self._proc: mp.process.BaseProcess | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._prep_executor: ThreadPoolExecutor | None = None
        self._renderers: dict[str, tuple[Any, Any]] = {}
        self._input_processors: dict[str, InputProcessor] = {}
        self._output_processors: dict[str, OutputProcessor] = {}
        self._pending_admits: dict[
            str,
            tuple[
                asyncio.Future[RequestHandle],
                asyncio.Queue[object],
                str,
                EngineCoreRequest,
                str | None,
            ],
        ] = {}
        self._pending_queries: dict[str, asyncio.Future[Any]] = {}
        self._streams: dict[str, asyncio.Queue[object]] = {}
        self._started = False
        self._closed = False
        self._fatal_error: BaseException | None = None

    @property
    def model_ids(self) -> tuple[str, ...]:
        return self._model_ids

    def _send_cmd_nowait(self, cmd: _IPCCommand) -> None:
        if self._cmd_sock is None:
            return
        frames = self._encoder.encode(cmd)
        fut = self._cmd_sock.send_multipart(frames, flags=zmq.NOBLOCK, copy=False)
        fut.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )

    async def _send_cmd(self, cmd: _IPCCommand) -> None:
        assert self._cmd_sock is not None
        frames = self._encoder.encode(cmd)
        await self._cmd_sock.send_multipart(frames, copy=False)

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("IPCAsyncCoopEngine is closed")
        if self._started:
            return
        try:
            self._ipc_dir = tempfile.mkdtemp(prefix="vllm_coop_ipc_")
            cmd_addr = f"ipc://{self._ipc_dir}/cmd.sock"
            out_addr = f"ipc://{self._ipc_dir}/out.sock"

            self._zmq_ctx = zmq.asyncio.Context()
            self._cmd_sock = self._zmq_ctx.socket(zmq.PUSH)
            self._out_sock = self._zmq_ctx.socket(zmq.PULL)
            self._cmd_sock.bind(cmd_addr)
            self._out_sock.bind(out_addr)

            # Spawn GPU EngineCore FIRST so GPU loading overlaps with CPU
            # frontend tokenizer/renderer initialization.
            mp_ctx = mp.get_context("spawn")
            self._proc = mp_ctx.Process(
                target=_coop_engine_core_proc,
                args=(self._config_path, cmd_addr, out_addr),
                name="coop-engine-core",
                daemon=False,
            )
            self._proc.start()

            self._prep_executor = ThreadPoolExecutor(
                max_workers=max(2, len(self._config.slots)),
                thread_name_prefix="coop-ipc-prep",
            )

            # Initialize CPU-only frontend renderers and processors.
            for spec in self._config.slots:
                cfg = spec.vllm_config
                renderer = renderer_from_config(cfg)
                if hasattr(renderer, "_join_mm_warmup"):
                    renderer._join_mm_warmup()
                mm_cache = getattr(renderer, "_mm_processor_cache", None)
                if mm_cache is not None and not isinstance(
                    mm_cache, MultiModalProcessorOnlyCache
                ):
                    renderer._mm_processor_cache = renderer._mm_processor_only_cache
                self._renderers[spec.model_id] = (renderer, cfg.model_config)
                self._input_processors[spec.model_id] = InputProcessor(cfg, renderer)
                self._output_processors[spec.model_id] = OutputProcessor(
                    renderer.tokenizer,
                    collect_stats=False,
                    stream_interval=cfg.scheduler_config.stream_interval,
                )
            set_torch_threads_for_runtime()

            # Wait for EngineCore child readiness. Always check buffered IPC
            # messages before failing on child exit so _InitErrorEvent is never
            # masked by a fast-exiting child process.
            while True:
                try:
                    frames = await asyncio.wait_for(
                        self._out_sock.recv_multipart(), timeout=1.0
                    )
                except asyncio.TimeoutError:
                    if not self._proc.is_alive():
                        rc = self._proc.exitcode
                        raise RuntimeError(
                            f"Coop IPC EngineCore exited during startup (rc={rc})"
                        ) from None
                    continue
                msg = self._decoder.decode(frames)
                if isinstance(msg, _ReadyEvent):
                    break
                if isinstance(msg, _InitErrorEvent):
                    raise RuntimeError(
                        f"Coop IPC EngineCore init failed: {msg.message}"
                    )

            self._started = True
            self._reader_task = asyncio.create_task(self._read_outputs_loop())
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        self._closed = True
        self._started = False
        with suppress(Exception):
            self._send_cmd_nowait(_StopCmd())
        if self._reader_task is not None:
            self._reader_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None
        if self._proc is not None:
            await asyncio.to_thread(self._proc.join, 10.0)
            if self._proc.is_alive():
                self._proc.terminate()
                await asyncio.to_thread(self._proc.join, 3.0)
            if self._proc.is_alive():
                self._proc.kill()
                await asyncio.to_thread(self._proc.join, 2.0)
            self._proc = None
        if self._cmd_sock is not None:
            self._cmd_sock.close(linger=0)
            self._cmd_sock = None
        if self._out_sock is not None:
            self._out_sock.close(linger=0)
            self._out_sock = None
        if self._zmq_ctx is not None:
            self._zmq_ctx.term()
            self._zmq_ctx = None
        if self._prep_executor is not None:
            self._prep_executor.shutdown(wait=True)
            self._prep_executor = None
        for renderer, _ in self._renderers.values():
            with suppress(Exception):
                renderer.shutdown()
        self._renderers.clear()
        self._input_processors.clear()
        self._output_processors.clear()
        if self._ipc_dir is not None:
            shutil.rmtree(self._ipc_dir, ignore_errors=True)
            self._ipc_dir = None

    async def __aenter__(self) -> IPCAsyncCoopEngine:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.aclose()

    def _check_ready(self) -> None:
        if self._fatal_error is not None:
            raise RuntimeError("IPCAsyncCoopEngine has failed") from self._fatal_error
        if not self._started or self._cmd_sock is None:
            raise RuntimeError("IPCAsyncCoopEngine is not started")

    async def _run_query(self, name: str, *, wait: bool = False) -> Any:
        self._check_ready()
        qid = uuid4().hex
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending_queries[qid] = fut
        try:
            await self._send_cmd(_QueryCmd(qid=qid, name=name, wait=wait))
        except BaseException:
            self._pending_queries.pop(qid, None)
            raise
        return await fut

    async def memory_ledger(self) -> MemoryLedgerSnapshot:
        return await self._run_query("memory_ledger")

    async def elastic_stats(self) -> ElasticStats:
        return await self._run_query("elastic_stats")

    async def spatial_stats(self) -> SpatialStats:
        return await self._run_query("spatial_stats")

    async def drain_telemetry(self, *, wait: bool = False) -> list[StepTelemetry]:
        return await self._run_query("drain_telemetry", wait=wait)

    async def render_chat(
        self,
        model_id: str,
        messages: list[Any],
        *,
        add_generation_prompt: bool = True,
    ) -> str | EngineInput:
        self._check_ready()
        if model_id not in self._renderers:
            raise KeyError(f"Unknown model_id {model_id!r}")
        if self._active_renders >= self._max_concurrent_renders:
            raise CoopQueueFullError("IPCAsyncCoopEngine render queue is full")
        renderer, model_config = self._renderers[model_id]
        has_structured = any(
            not isinstance(msg.get("content", ""), str) for msg in messages
        )
        is_mm = (
            getattr(model_config, "supports_multimodal_inputs", False)
            or has_structured
        )
        self._active_renders += 1
        try:
            if is_mm and hasattr(renderer, "render_chat_async"):
                _, (eng_input,) = await renderer.render_chat_async(
                    [messages],
                    ChatParams(
                        chat_template_kwargs={
                            "add_generation_prompt": add_generation_prompt
                        }
                    ),
                )
                return eng_input
            executor = (
                getattr(renderer, "_mm_executor", None)
                if is_mm
                else self._prep_executor
            )
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                executor,
                lambda: render_slot_chat(
                    renderer,
                    model_config,
                    messages,
                    add_generation_prompt=add_generation_prompt,
                ),
            )
        finally:
            self._active_renders -= 1

    async def generate(
        self,
        model_id: str,
        prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
        sampling_params: SamplingParams,
        *,
        request_id: str | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        self._check_ready()
        if len(self._pending_admits) >= self._max_pending_commands:
            raise CoopQueueFullError("IPCAsyncCoopEngine command queue is full")
        if self._active_renders >= self._max_concurrent_renders:
            raise CoopQueueFullError("IPCAsyncCoopEngine render queue is full")
        req_id = request_id or uuid4().hex
        processor = self._input_processors[model_id]
        loop = asyncio.get_running_loop()
        is_mm = is_unrendered_multimodal_prompt(prompt)
        executor = (
            getattr(processor.renderer, "_mm_executor", None)
            if is_mm
            else self._prep_executor
        )
        self._active_renders += 1
        try:
            req, prompt_text = await loop.run_in_executor(
                executor,
                prepare_slot_request,
                processor,
                req_id,
                prompt,
                sampling_params,
            )
        finally:
            self._active_renders -= 1

        self._check_ready()
        queue: asyncio.Queue[object] = asyncio.Queue()
        admit_fut: asyncio.Future[RequestHandle] = loop.create_future()
        tag = uuid4().hex
        self._pending_admits[tag] = (admit_fut, queue, model_id, req, prompt_text)
        # EngineCoreRequest types prompt_token_ids as np.ndarray at runtime for
        # zero-copy Msgpack IPC (matching native EngineCoreClient).
        if req.prompt_token_ids is not None and not isinstance(
            req.prompt_token_ids, np.ndarray
        ):
            prompt_ids: Any = np.asarray(req.prompt_token_ids, dtype=np.int32)
            wire_req = replace(req, prompt_token_ids=prompt_ids)
        else:
            wire_req = req
        try:
            await self._send_cmd(_AddCmd(tag=tag, model_id=model_id, request=wire_req))
        except BaseException:
            self._pending_admits.pop(tag, None)
            raise

        handle: RequestHandle | None = None
        finished = False
        try:
            handle = await admit_fut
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
            if not finished and not self._closed:
                if (
                    handle is None
                    and admit_fut.done()
                    and not admit_fut.cancelled()
                ):
                    with suppress(BaseException):
                        handle = admit_fut.result()
                if handle is not None:
                    # Non-blocking send cannot be interrupted by CancelledError.
                    with suppress(Exception):
                        self._send_cmd_nowait(_CancelCmd(handle=handle))

    async def _read_outputs_loop(self) -> None:
        assert self._out_sock is not None
        try:
            while not self._closed:
                try:
                    frames = await asyncio.wait_for(
                        self._out_sock.recv_multipart(), timeout=1.0
                    )
                except asyncio.TimeoutError:
                    if self._proc is None or not self._proc.is_alive():
                        rc = self._proc.exitcode if self._proc is not None else None
                        raise RuntimeError(
                            f"Coop IPC EngineCore process exited unexpectedly (rc={rc})"
                        ) from None
                    continue

                msg = self._decoder.decode(frames)
                if isinstance(msg, _AdmittedEvent):
                    pending = self._pending_admits.pop(msg.tag, None)
                    if pending is None:
                        if msg.handle is not None:
                            with suppress(Exception):
                                self._send_cmd_nowait(_CancelCmd(handle=msg.handle))
                        continue
                    fut, queue, model_id, req, prompt_text = pending
                    if msg.error_message is not None:
                        if not fut.done():
                            fut.set_exception(
                                _rebuild_error(msg.error_kind, msg.error_message)
                            )
                        continue
                    handle = msg.handle
                    assert handle is not None
                    if fut.done():
                        # Client cancelled before admission completed; cancel on GPU.
                        with suppress(Exception):
                            self._send_cmd_nowait(_CancelCmd(handle=handle))
                        continue
                    internal_id = handle.internal_request_id
                    params = req.sampling_params
                    assert params is not None
                    try:
                        self._output_processors[model_id].add_request(
                            replace(
                                req,
                                request_id=internal_id,
                                external_req_id=req.request_id,
                            ),
                            prompt_text,
                            queue=RequestOutputCollector(
                                params.output_kind, internal_id
                            ),
                        )
                    except BaseException as err:
                        with suppress(Exception):
                            self._send_cmd_nowait(_CancelCmd(handle=handle))
                        fut.set_exception(err)
                        continue
                    self._streams[internal_id] = queue
                    fut.set_result(handle)
                elif isinstance(msg, _StepsEvent):
                    for handle, core_out in msg.entries:
                        mid = handle.model_id
                        internal_id = handle.internal_request_id
                        processor = self._output_processors[mid]
                        state = processor.request_states.get(internal_id)
                        if state is None:
                            continue
                        output_kind = state.output_kind
                        collector = state.queue
                        assert collector is not None
                        cancelled = core_out.finish_reason == FinishReason.ABORT
                        if cancelled:
                            collector.get_nowait()
                            processor.abort_requests([internal_id], internal=True)
                        else:
                            processed = processor.process_outputs([core_out])
                            if processed.reqs_to_abort:
                                with suppress(Exception):
                                    self._send_cmd_nowait(
                                        _AbortCmd(
                                            model_id=mid,
                                            internal_ids=list(processed.reqs_to_abort),
                                        )
                                    )
                        finished = not processor.has_request(internal_id)
                        out = collector.get_nowait()
                        if out is None:
                            continue
                        assert isinstance(out, RequestOutput)
                        q = self._streams.get(internal_id)
                        if q is None:
                            continue
                        if cancelled:
                            self._streams.pop(internal_id, None)
                            q.put_nowait(_SENTINEL)
                            continue
                        if finished:
                            self._streams.pop(internal_id, None)
                        if finished or output_kind == RequestOutputKind.DELTA:
                            q.put_nowait(out)
                        else:
                            cloned = copy(out)
                            cloned.outputs = [
                                clone_completion_output(c) for c in out.outputs
                            ]
                            q.put_nowait(cloned)
                elif isinstance(
                    msg,
                    (
                        _LedgerQueryResult,
                        _ElasticQueryResult,
                        _SpatialQueryResult,
                        _TelemetryQueryResult,
                    ),
                ):
                    fut = self._pending_queries.pop(msg.qid, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg.value)
                elif isinstance(msg, _ErrorQueryResult):
                    fut = self._pending_queries.pop(msg.qid, None)
                    if fut is not None and not fut.done():
                        fut.set_exception(_rebuild_error(msg.error_kind, msg.message))
                elif isinstance(msg, _FatalEvent):
                    self._fatal_error = RuntimeError(msg.message)
                    break
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._fatal_error = error
            logger.exception("IPCAsyncCoopEngine output reader failed")
        finally:
            err = self._fatal_error or RuntimeError("IPCAsyncCoopEngine closed")
            for fut, q, *_ in self._pending_admits.values():
                if not fut.done():
                    fut.set_exception(err)
                q.put_nowait(err)
            self._pending_admits.clear()
            for fut in self._pending_queries.values():
                if not fut.done():
                    fut.set_exception(err)
            self._pending_queries.clear()
            for q in self._streams.values():
                q.put_nowait(err)
            self._streams.clear()
