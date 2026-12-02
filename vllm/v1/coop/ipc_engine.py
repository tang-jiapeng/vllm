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
    and per-slot completion waiters — completely isolated from frontend GIL.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import pickle
import shutil
import tempfile
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import copy
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any
from uuid import uuid4

import zmq
import zmq.asyncio

from vllm.inputs import EngineInput, TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers import renderer_from_config
from vllm.renderers.params import ChatParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.coop.async_engine import CoopQueueFullError
from vllm.v1.coop.config import CoopConfig
from vllm.v1.coop.engine_core import CoopEngineCore
from vllm.v1.coop.entrypoint import prepare_slot_request, render_slot_chat
from vllm.v1.coop.memory import ElasticStats, MemoryLedgerSnapshot
from vllm.v1.coop.slot import RequestHandle
from vllm.v1.coop.telemetry import SpatialStats, StepTelemetry
from vllm.v1.engine import FinishReason
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

logger = init_logger(__name__)

_SENTINEL = object()


def _dumps(obj: Any) -> bytes:
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def _loads(data: bytes) -> Any:
    return pickle.loads(data)


def _coop_engine_core_proc(
    config_path: str, cmd_addr: str, out_addr: str
) -> None:
    """Dedicated GPU child process running `CoopEngineCore` over ZMQ IPC."""
    from vllm.v1.coop.serving import load_coop_config

    ctx = zmq.Context()
    cmd_sock = ctx.socket(zmq.PULL)
    out_sock = ctx.socket(zmq.PUSH)
    cmd_sock.connect(cmd_addr)
    out_sock.connect(out_addr)

    stop_ev = Event()
    wakeup = Event()
    cmd_q: Queue[tuple[Any, ...]] = Queue()

    def _cmd_reader() -> None:
        poller = zmq.Poller()
        poller.register(cmd_sock, zmq.POLLIN)
        while not stop_ev.is_set():
            events = dict(poller.poll(timeout=50))
            if cmd_sock in events:
                try:
                    msg = _loads(cmd_sock.recv(flags=zmq.NOBLOCK))
                except zmq.Again:
                    continue
                except Exception:
                    break
                cmd_q.put(msg)
                wakeup.set()
                if msg and msg[0] == "stop":
                    break

    engine: CoopEngineCore | None = None
    reader = Thread(target=_cmd_reader, name="coop-ipc-cmd-reader", daemon=True)
    try:
        config = load_coop_config(config_path)
        engine = CoopEngineCore(config)
        engine.set_wakeup_event(wakeup)
        reader.start()
        out_sock.send(_dumps(("ready", None)))
    except BaseException as error:
        logger.exception("Coop IPC EngineCore failed to initialize")
        with suppress(Exception):
            out_sock.send(_dumps(("init_error", f"{type(error).__name__}: {error}")))
        stop_ev.set()
        if engine is not None:
            with suppress(Exception):
                engine.close()
        cmd_sock.close(linger=0)
        out_sock.close(linger=0)
        ctx.term()
        return

    try:
        while not stop_ev.is_set():
            wakeup.clear()
            for _ in range(64):
                try:
                    msg = cmd_q.get_nowait()
                except Empty:
                    break
                kind = msg[0]
                if kind == "stop":
                    stop_ev.set()
                    break
                if kind == "add":
                    _, tag, model_id, request = msg
                    try:
                        handle = engine.add_request(model_id, request)
                        out_sock.send(_dumps(("admitted", tag, handle, None)))
                    except BaseException as err:
                        out_sock.send(
                            _dumps(("admitted", tag, None, f"{type(err).__name__}: {err}"))
                        )
                elif kind == "cancel":
                    _, handle = msg
                    engine.cancel(handle)
                elif kind == "abort":
                    _, model_id, req_ids = msg
                    with suppress(Exception):
                        engine.abort_requests(model_id, req_ids)
                elif kind == "query":
                    _, qid, qname, kwargs = msg
                    try:
                        val = getattr(engine, qname)(**kwargs)
                        out_sock.send(_dumps(("query_result", qid, val, None)))
                    except BaseException as err:
                        out_sock.send(
                            _dumps(
                                ("query_result", qid, None, f"{type(err).__name__}: {err}")
                            )
                        )
            if stop_ev.is_set():
                break
            if engine.has_unfinished_requests():
                steps = engine.poll_steps()
                if steps:
                    out_sock.send(_dumps(("steps", steps)))
                elif cmd_q.empty():
                    wait_s = (
                        0.05 if engine.has_event_waiters_for_all_in_flight() else 0.0005
                    )
                    wakeup.wait(timeout=wait_s)
            elif cmd_q.empty():
                engine.maintain_idle()
                wakeup.wait(timeout=0.05)
    except BaseException as error:
        logger.exception("Coop IPC EngineCore loop failed")
        with suppress(Exception):
            out_sock.send(_dumps(("fatal", f"{type(error).__name__}: {error}")))
    finally:
        stop_ev.set()
        reader.join(timeout=2.0)
        with suppress(Exception):
            engine.close()
        cmd_sock.close(linger=0)
        out_sock.close(linger=0)
        ctx.term()


class IPCAsyncCoopEngine:
    """2-process Coop engine with identical async API to `AsyncCoopEngine`."""

    def __init__(
        self,
        config_path: str | Path,
        config: CoopConfig,
        *,
        max_pending_commands: int = 256,
    ) -> None:
        self._config_path = str(Path(config_path).resolve())
        self._config = config
        self._model_ids = tuple(slot.model_id for slot in config.slots)
        self._max_pending_commands = max_pending_commands
        self._ipc_dir: str | None = None
        self._zmq_ctx: zmq.asyncio.Context | None = None
        self._cmd_sock: zmq.asyncio.Socket | None = None
        self._out_sock: zmq.asyncio.Socket | None = None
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
                Any,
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

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("IPCAsyncCoopEngine is closed")
        if self._started:
            return
        self._ipc_dir = tempfile.mkdtemp(prefix="vllm_coop_ipc_")
        cmd_addr = f"ipc://{self._ipc_dir}/cmd.sock"
        out_addr = f"ipc://{self._ipc_dir}/out.sock"

        self._zmq_ctx = zmq.asyncio.Context()
        self._cmd_sock = self._zmq_ctx.socket(zmq.PUSH)
        self._out_sock = self._zmq_ctx.socket(zmq.PULL)
        self._cmd_sock.bind(cmd_addr)
        self._out_sock.bind(out_addr)
        self._prep_executor = ThreadPoolExecutor(
            max_workers=max(2, len(self._config.slots)),
            thread_name_prefix="coop-ipc-prep",
        )

        # Initialize CPU-only frontend renderers and processors (zero GPU init).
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

        mp_ctx = mp.get_context("spawn")
        self._proc = mp_ctx.Process(
            target=_coop_engine_core_proc,
            args=(self._config_path, cmd_addr, out_addr),
            name="coop-engine-core",
            daemon=False,
        )
        self._proc.start()

        # Wait for EngineCore child readiness.
        while True:
            if not self._proc.is_alive():
                await self.aclose()
                raise RuntimeError(
                    f"Coop IPC EngineCore exited during startup (rc={self._proc.exitcode})"
                )
            try:
                raw = await asyncio.wait_for(self._out_sock.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            msg = _loads(raw)
            if msg[0] == "ready":
                break
            if msg[0] == "init_error":
                await self.aclose()
                raise RuntimeError(f"Coop IPC EngineCore init failed: {msg[1]}")

        self._started = True
        self._reader_task = asyncio.create_task(self._read_outputs_loop())

    async def aclose(self) -> None:
        self._closed = True
        self._started = False
        if self._cmd_sock is not None:
            with suppress(Exception):
                await self._cmd_sock.send(_dumps(("stop",)), flags=zmq.NOBLOCK)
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

    async def _run_query(self, name: str, **kwargs: Any) -> Any:
        self._check_ready()
        assert self._cmd_sock is not None
        qid = uuid4().hex
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending_queries[qid] = fut
        await self._cmd_sock.send(_dumps(("query", qid, name, kwargs)))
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
        renderer, model_config = self._renderers[model_id]
        has_structured = any(
            not isinstance(msg.get("content", ""), str) for msg in messages
        )
        is_mm = (
            getattr(model_config, "supports_multimodal_inputs", False)
            or has_structured
        )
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
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._prep_executor,
            lambda: render_slot_chat(
                renderer,
                model_config,
                messages,
                add_generation_prompt=add_generation_prompt,
            ),
        )

    async def generate(
        self,
        model_id: str,
        prompt: str | list[int] | TokensPrompt | TextPrompt | EngineInput,
        sampling_params: SamplingParams,
        *,
        request_id: str | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        self._check_ready()
        assert self._cmd_sock is not None
        if len(self._pending_admits) >= self._max_pending_commands:
            raise CoopQueueFullError("IPCAsyncCoopEngine command queue is full")
        req_id = request_id or uuid4().hex
        processor = self._input_processors[model_id]
        loop = asyncio.get_running_loop()
        req, prompt_text = await loop.run_in_executor(
            self._prep_executor,
            prepare_slot_request,
            processor,
            req_id,
            prompt,
            sampling_params,
        )
        queue: asyncio.Queue[object] = asyncio.Queue()
        admit_fut: asyncio.Future[RequestHandle] = loop.create_future()
        tag = uuid4().hex
        self._pending_admits[tag] = (admit_fut, queue, model_id, req, prompt_text)
        await self._cmd_sock.send(_dumps(("add", tag, model_id, req)))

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
            if not finished and handle is not None and not self._closed:
                with suppress(Exception):
                    await self._cmd_sock.send(_dumps(("cancel", handle)))

    async def _read_outputs_loop(self) -> None:
        assert self._out_sock is not None
        assert self._cmd_sock is not None
        try:
            while not self._closed:
                raw = await self._out_sock.recv()
                msg = _loads(raw)
                kind = msg[0]
                if kind == "admitted":
                    _, tag, handle, err = msg
                    pending = self._pending_admits.pop(tag, None)
                    if pending is None:
                        continue
                    fut, queue, model_id, req, prompt_text = pending
                    if err is not None:
                        if not fut.done():
                            fut.set_exception(ValueError(err))
                        continue
                    internal_id = handle.internal_request_id
                    params = req.sampling_params
                    assert params is not None
                    self._streams[internal_id] = queue
                    from msgspec.structs import replace

                    self._output_processors[model_id].add_request(
                        replace(
                            req,
                            request_id=internal_id,
                            external_req_id=req.request_id,
                        ),
                        prompt_text,
                        queue=RequestOutputCollector(params.output_kind, internal_id),
                    )
                    if not fut.done():
                        fut.set_result(handle)
                elif kind == "steps":
                    _, steps = msg
                    for step in steps:
                        for entry in step.outputs:
                            handle = entry.handle
                            mid = handle.model_id
                            internal_id = handle.internal_request_id
                            processor = self._output_processors[mid]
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
                                    await self._cmd_sock.send(
                                        _dumps(
                                            (
                                                "abort",
                                                mid,
                                                list(processed.reqs_to_abort),
                                            )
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
                                    CompletionOutput(
                                        index=c.index,
                                        text=c.text,
                                        token_ids=list(c.token_ids),
                                        cumulative_logprob=c.cumulative_logprob,
                                        logprobs=list(c.logprobs)
                                        if c.logprobs is not None
                                        else None,
                                        finish_reason=c.finish_reason,
                                        stop_reason=c.stop_reason,
                                        lora_request=c.lora_request,
                                    )
                                    for c in out.outputs
                                ]
                                q.put_nowait(cloned)
                elif kind == "query_result":
                    _, qid, val, err = msg
                    fut = self._pending_queries.pop(qid, None)
                    if fut is not None and not fut.done():
                        if err is not None:
                            fut.set_exception(RuntimeError(err))
                        else:
                            fut.set_result(val)
                elif kind == "fatal":
                    self._fatal_error = RuntimeError(msg[1])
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
