# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Experimental OpenAI-compatible HTTP server for multi-model Coop serving."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore[assignment]

from vllm import envs
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.coop.async_engine import AsyncCoopEngine, CoopQueueFullError
from vllm.v1.coop.config import CoopConfig, SlotSpec


def _sse_data(payload: dict[str, Any]) -> bytes:
    if orjson is not None:
        return b"data: " + orjson.dumps(payload) + b"\n\n"
    return f"data: {json.dumps(payload)}\n\n".encode()


def _openai_error(
    status_code: int, message: str, error_type: str = "invalid_request_error"
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": status_code,
            }
        },
    )


class _CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt: str | list[int]
    max_tokens: int = Field(default=64, gt=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False
    stream: bool = False


class _TextContentPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["text"]
    text: str


class _ImageUrlPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1)
    detail: Literal["auto", "low", "high"] | None = None


class _ImageUrlContentPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url"]
    image_url: _ImageUrlPayload


class _ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str | list[_TextContentPart | _ImageUrlContentPart]


class _ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[_ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False
    stream: bool = False


def load_coop_config(path: str | Path) -> CoopConfig:
    """Load a multi-model `CoopConfig` from a YAML or JSON configuration file."""
    config_path = Path(path)
    raw = (
        json.loads(config_path.read_text())
        if config_path.suffix.lower() == ".json"
        else yaml.safe_load(config_path.read_text())
    )
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("slots"), list)
        or not raw["slots"]
    ):
        raise ValueError("Coop config file must define a non-empty 'slots' list")

    slots: list[SlotSpec] = []
    for entry in raw["slots"]:
        model_id = entry["model_id"]
        engine_kwargs: dict[str, Any] = dict(entry.get("engine_args", {}))
        if "compilation_config" in engine_kwargs:
            raise ValueError(
                "Configure Graphs via 'cudagraph_decode_only' instead of "
                "'compilation_config'"
            )
        engine_kwargs.setdefault("model", entry["model"])
        engine_kwargs.setdefault("language_model_only", True)
        engine_kwargs.setdefault("enable_chunked_prefill", True)
        engine_kwargs.setdefault("enable_prefix_caching", False)
        engine_kwargs.setdefault("enable_extensible_kv_cache", False)
        engine_kwargs.setdefault("async_scheduling", True)
        engine_kwargs.setdefault("max_num_seqs", 4)
        engine_kwargs.setdefault("stream_interval", 1)

        use_graph = entry.get("cudagraph_decode_only", True)
        use_compile = bool(entry.get("torch_compile", False))
        use_encoder_graph = bool(entry.get("cudagraph_mm_encoder", False))
        cg_mode_name = entry.get("cudagraph_mode")
        parsed_cg_mode: CUDAGraphMode | None = None
        if cg_mode_name is not None:
            if not isinstance(cg_mode_name, str):
                raise ValueError(
                    f"Slot {model_id!r}: cudagraph_mode must be a string, got "
                    f"{type(cg_mode_name).__name__}"
                )
            try:
                parsed_cg_mode = CUDAGraphMode[cg_mode_name.upper()]
            except KeyError as exc:
                raise ValueError(
                    f"Slot {model_id!r}: unknown cudagraph_mode {cg_mode_name!r}"
                ) from exc
        if use_compile:
            engine_kwargs["enforce_eager"] = False
            compilation = CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=(
                    parsed_cg_mode
                    if parsed_cg_mode is not None
                    else CUDAGraphMode.FULL_AND_PIECEWISE
                ),
                cudagraph_mm_encoder=use_encoder_graph,
            )
        elif parsed_cg_mode is not None:
            engine_kwargs["enforce_eager"] = parsed_cg_mode == CUDAGraphMode.NONE
            max_seqs = int(engine_kwargs["max_num_seqs"])
            compilation = CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=parsed_cg_mode,
                cudagraph_mm_encoder=use_encoder_graph,
                decode_cudagraph_capture_request_sizes=(
                    list(range(1, max_seqs + 1))
                    if parsed_cg_mode == CUDAGraphMode.FULL_DECODE_ONLY
                    else None
                ),
            )
        elif use_graph:
            engine_kwargs["enforce_eager"] = False
            max_seqs = int(engine_kwargs["max_num_seqs"])
            compilation = CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_mm_encoder=use_encoder_graph,
                decode_cudagraph_capture_request_sizes=list(range(1, max_seqs + 1)),
            )
        else:
            engine_kwargs["enforce_eager"] = True
            compilation = CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.NONE,
                cudagraph_mm_encoder=use_encoder_graph,
            )

        vllm_cfg = EngineArgs(
            **engine_kwargs, compilation_config=compilation
        ).create_engine_config()
        slots.append(
            SlotSpec(
                model_id=model_id,
                vllm_config=vllm_cfg,
                max_queued_reqs=entry.get("max_queued_reqs", 64),
                static_cache_fraction=entry.get("static_cache_fraction"),
                min_kv_fraction=entry.get("min_kv_fraction"),
                gpu_time_weight=float(entry.get("gpu_time_weight", 1.0)),
                stream_priority=int(entry.get("stream_priority", 0)),
            )
        )

    soft_limit = raw.get("device_soft_limit_bytes")
    if soft_limit is None and "device_soft_limit_gib" in raw:
        soft_limit = int(float(raw["device_soft_limit_gib"]) * (1 << 30))
    if soft_limit is None:
        raise ValueError(
            "Coop config must set device_soft_limit_bytes or device_soft_limit_gib"
        )

    peer_chunk = raw.get("peer_aware_chunk_tokens")
    vmm_chunk = raw.get("vmm_chunk_bytes")
    max_conc_slots = raw.get("max_concurrent_slots")
    max_conc_prefills = raw.get("max_concurrent_prefills")
    return CoopConfig(
        slots=tuple(slots),
        device_soft_limit_bytes=int(soft_limit),
        safety_margin_bytes=int(raw.get("safety_margin_bytes", 2 << 30)),
        async_pipeline=bool(raw.get("async_pipeline", True)),
        elastic_mode=raw.get("elastic_mode", "shared_vmm"),
        elastic_backend=raw.get("elastic_backend", "auto"),
        reclaim_idle_after_ms=float(raw.get("reclaim_idle_after_ms", 0.0)),
        active_shrink_headroom_blocks=int(raw.get("active_shrink_headroom_blocks", 2)),
        spatial_mode=raw.get("spatial_mode", "off"),
        spatial_min_speedup_ratio=float(raw.get("spatial_min_speedup_ratio", 1.02)),
        scheduling_policy=raw.get("scheduling_policy", "round_robin"),
        graph_pool_mode=raw.get("graph_pool_mode", "shared"),
        peer_aware_chunk_tokens=int(peer_chunk) if peer_chunk is not None else None,
        vmm_rebalance_cooldown_ms=float(raw.get("vmm_rebalance_cooldown_ms", 0.0)),
        vmm_tail_compaction=bool(raw.get("vmm_tail_compaction", False)),
        weight_elasticity=raw.get("weight_elasticity", "resident"),
        offload_weights_after_ms=float(raw.get("offload_weights_after_ms", 0.0)),
        enable_step_telemetry=bool(raw.get("enable_step_telemetry", False)),
        initial_kv_mode=raw.get("initial_kv_mode", "working_set"),
        vmm_chunk_bytes=int(vmm_chunk) if vmm_chunk is not None else (16 << 20),
        max_concurrent_slots=(
            int(max_conc_slots) if max_conc_slots is not None else None
        ),
        max_concurrent_prefills=(
            int(max_conc_prefills) if max_conc_prefills is not None else None
        ),
    )


def _sampling_params(
    req: _CompletionRequest | _ChatCompletionRequest,
) -> SamplingParams:
    if isinstance(req, _ChatCompletionRequest):
        max_tokens = req.max_completion_tokens or req.max_tokens or 64
    else:
        max_tokens = req.max_tokens
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        seed=req.seed,
        stop=req.stop,
        ignore_eos=req.ignore_eos,
        output_kind=(
            RequestOutputKind.DELTA if req.stream else RequestOutputKind.FINAL_ONLY
        ),
    )


def _check_model(engine: AsyncCoopEngine, model_id: str) -> JSONResponse | None:
    if model_id not in engine.model_ids:
        return _openai_error(404, f"Model {model_id!r} not found")
    return None


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def build_coop_app(
    engine: AsyncCoopEngine,
    *,
    manage_lifecycle: bool = False,
    api_keys: Sequence[str] | None = None,
) -> FastAPI:
    """Create a FastAPI app serving all `N` co-resident models in `engine`."""
    req_counts: dict[str, int] = {mid: 0 for mid in engine.model_ids}
    prompt_tok_counts: dict[str, int] = {mid: 0 for mid in engine.model_ids}
    completion_tok_counts: dict[str, int] = {mid: 0 for mid in engine.model_ids}

    def _record_usage(
        model_id: str, prompt_tokens: int, completion_tokens: int
    ) -> None:
        req_counts[model_id] = req_counts.get(model_id, 0) + 1
        prompt_tok_counts[model_id] = prompt_tok_counts.get(model_id, 0) + prompt_tokens
        completion_tok_counts[model_id] = (
            completion_tok_counts.get(model_id, 0) + completion_tokens
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_lifecycle:
            await engine.start()
        try:
            yield
        finally:
            if manage_lifecycle:
                await engine.aclose()

    app = FastAPI(title="vLLM Multi-Model Coop Server", lifespan=lifespan)
    # Enforce native Bearer authentication when --api-key or VLLM_API_KEY is set.
    tokens = [
        k for k in (api_keys if api_keys is not None else [envs.VLLM_API_KEY]) if k
    ]
    if tokens:
        from vllm.entrypoints.serve.middleware.authenticate import (
            AuthenticationMiddleware,
        )

        app.add_middleware(AuthenticationMiddleware, tokens=tokens)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "models": list(engine.model_ids)}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        created = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": created,
                    "owned_by": "vllm-coop",
                }
                for mid in engine.model_ids
            ],
        }

    @app.get("/v1/coop/stats")
    async def coop_stats() -> dict[str, Any]:
        ledger = await engine.memory_ledger()
        elastic = await engine.elastic_stats()
        spatial = await engine.spatial_stats()
        return {
            "models": list(engine.model_ids),
            "memory_ledger": {
                "cache_budget": ledger.cache_budget,
                "available_cache_bytes": ledger.available_cache_bytes,
                "slot_bytes": dict(ledger.slot_bytes),
                "device_memory": asdict(ledger.device_memory),
            },
            "elastic_stats": asdict(elastic),
            "spatial_stats": asdict(spatial),
        }

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        ledger = await engine.memory_ledger()
        elastic = await engine.elastic_stats()
        spatial = await engine.spatial_stats()
        lines = [
            "# HELP vllm_coop_cache_budget_bytes Shared KV cache budget in bytes.",
            "# TYPE vllm_coop_cache_budget_bytes gauge",
            f"vllm_coop_cache_budget_bytes {ledger.cache_budget}",
            "# HELP vllm_coop_available_cache_bytes Free shared KV cache bytes.",
            "# TYPE vllm_coop_available_cache_bytes gauge",
            f"vllm_coop_available_cache_bytes {ledger.available_cache_bytes}",
            "# HELP vllm_coop_slot_kv_bytes Physical KV cache bytes per slot.",
            "# TYPE vllm_coop_slot_kv_bytes gauge",
        ]
        for mid in engine.model_ids:
            label = _prom_escape(mid)
            lines.append(
                f'vllm_coop_slot_kv_bytes{{model="{label}"}} '
                f"{ledger.slot_bytes.get(mid, 0)}"
            )
        lines.extend(
            [
                "# HELP vllm_coop_requests_total Completed HTTP requests per slot.",
                "# TYPE vllm_coop_requests_total counter",
            ]
        )
        for mid in engine.model_ids:
            label = _prom_escape(mid)
            lines.append(
                f'vllm_coop_requests_total{{model="{label}"}} {req_counts.get(mid, 0)}'
            )
        lines.extend(
            [
                "# HELP vllm_coop_prompt_tokens_total Prompt tokens processed.",
                "# TYPE vllm_coop_prompt_tokens_total counter",
            ]
        )
        for mid in engine.model_ids:
            label = _prom_escape(mid)
            lines.append(
                f'vllm_coop_prompt_tokens_total{{model="{label}"}} '
                f"{prompt_tok_counts.get(mid, 0)}"
            )
        lines.extend(
            [
                "# HELP vllm_coop_completion_tokens_total Completion tokens generated.",
                "# TYPE vllm_coop_completion_tokens_total counter",
            ]
        )
        for mid in engine.model_ids:
            label = _prom_escape(mid)
            lines.append(
                f'vllm_coop_completion_tokens_total{{model="{label}"}} '
                f"{completion_tok_counts.get(mid, 0)}"
            )
        lines.extend(
            [
                "# TYPE vllm_coop_vmm_reclaims_total counter",
                f"vllm_coop_vmm_reclaims_total {elastic.reclaim_count}",
                "# TYPE vllm_coop_vmm_active_shrinks_total counter",
                f"vllm_coop_vmm_active_shrinks_total {elastic.active_shrink_count}",
                "# TYPE vllm_coop_vmm_compactions_total counter",
                f"vllm_coop_vmm_compactions_total {elastic.compaction_count}",
                "# TYPE vllm_coop_vmm_compacted_blocks_total counter",
                f"vllm_coop_vmm_compacted_blocks_total {elastic.compacted_blocks}",
                "# TYPE vllm_coop_weight_offloads_total counter",
                f"vllm_coop_weight_offloads_total {elastic.weight_offload_count}",
                "# TYPE vllm_coop_weight_wakes_total counter",
                f"vllm_coop_weight_wakes_total {elastic.weight_wake_count}",
                "# TYPE vllm_coop_spatial_overlapped_steps_total counter",
                f"vllm_coop_spatial_overlapped_steps_total {spatial.overlapped_steps}",
                "# TYPE vllm_coop_spatial_serialized_steps_total counter",
                f"vllm_coop_spatial_serialized_steps_total {spatial.serialized_steps}",
                "# TYPE vllm_coop_spatial_ooo_completions_total counter",
                (
                    "vllm_coop_spatial_ooo_completions_total "
                    f"{spatial.out_of_order_completions}"
                ),
            ]
        )
        return PlainTextResponse(
            "\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/completions", response_model=None)
    async def completions(req: _CompletionRequest) -> Any:
        if (err := _check_model(engine, req.model)) is not None:
            return err
        try:
            params = _sampling_params(req)
        except (ValueError, VLLMValidationError) as error:
            return _openai_error(400, str(error))
        req_id = f"cmpl-{uuid4().hex}"
        created = int(time.time())

        if req.stream:

            async def event_stream() -> AsyncIterator[bytes]:
                prompt_tokens = 0
                completion_tokens = 0
                completed = False
                try:
                    async for out in engine.generate(
                        req.model, req.prompt, params, request_id=req_id
                    ):
                        if not prompt_tokens and out.prompt_token_ids is not None:
                            prompt_tokens = len(out.prompt_token_ids)
                        choice = out.outputs[0]
                        completion_tokens += len(choice.token_ids)
                        if out.finished:
                            completed = True
                        payload = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": choice.text,
                                    "finish_reason": choice.finish_reason,
                                }
                            ],
                        }
                        yield _sse_data(payload)
                    if completed:
                        _record_usage(req.model, prompt_tokens, completion_tokens)
                except (ValueError, VLLMValidationError, CoopQueueFullError) as error:
                    err_body = {
                        "error": {
                            "message": str(error),
                            "type": (
                                "rate_limit_error"
                                if isinstance(error, CoopQueueFullError)
                                else "invalid_request_error"
                            ),
                        }
                    }
                    yield _sse_data(err_body)
                yield b"data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            final = None
            async for out in engine.generate(
                req.model, req.prompt, params, request_id=req_id
            ):
                final = out
        except CoopQueueFullError as error:
            return _openai_error(429, str(error), "rate_limit_error")
        except (ValueError, VLLMValidationError) as error:
            return _openai_error(400, str(error))
        if final is None:
            return _openai_error(503, "Request cancelled", "server_error")
        choice = final.outputs[0]
        prompt_tokens = len(final.prompt_token_ids or ())
        completion_tokens = len(choice.token_ids)
        _record_usage(req.model, prompt_tokens, completion_tokens)
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "text": choice.text,
                    "finish_reason": choice.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(req: _ChatCompletionRequest) -> Any:
        if (err := _check_model(engine, req.model)) is not None:
            return err
        try:
            params = _sampling_params(req)
            prompt = await engine.render_chat(
                req.model, [m.model_dump(exclude_none=True) for m in req.messages]
            )
        except CoopQueueFullError as error:
            return _openai_error(429, str(error), "rate_limit_error")
        except (ValueError, VLLMValidationError) as error:
            return _openai_error(400, str(error))
        req_id = f"chatcmpl-{uuid4().hex}"
        created = int(time.time())

        if req.stream:

            async def event_stream() -> AsyncIterator[bytes]:
                first = True
                prompt_tokens = 0
                completion_tokens = 0
                completed = False
                try:
                    async for out in engine.generate(
                        req.model, prompt, params, request_id=req_id
                    ):
                        if not prompt_tokens and out.prompt_token_ids is not None:
                            prompt_tokens = len(out.prompt_token_ids)
                        choice = out.outputs[0]
                        completion_tokens += len(choice.token_ids)
                        if out.finished:
                            completed = True
                        delta: dict[str, Any] = {"content": choice.text}
                        if first:
                            delta["role"] = "assistant"
                            first = False
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": choice.finish_reason,
                                }
                            ],
                        }
                        yield _sse_data(payload)
                    if completed:
                        _record_usage(req.model, prompt_tokens, completion_tokens)
                except (ValueError, VLLMValidationError, CoopQueueFullError) as error:
                    err_body = {
                        "error": {
                            "message": str(error),
                            "type": (
                                "rate_limit_error"
                                if isinstance(error, CoopQueueFullError)
                                else "invalid_request_error"
                            ),
                        }
                    }
                    yield _sse_data(err_body)
                yield b"data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            final = None
            async for out in engine.generate(
                req.model, prompt, params, request_id=req_id
            ):
                final = out
        except CoopQueueFullError as error:
            return _openai_error(429, str(error), "rate_limit_error")
        except (ValueError, VLLMValidationError) as error:
            return _openai_error(400, str(error))
        if final is None:
            return _openai_error(503, "Request cancelled", "server_error")
        choice = final.outputs[0]
        prompt_tokens = len(final.prompt_token_ids or ())
        completion_tokens = len(choice.token_ids)
        _record_usage(req.model, prompt_tokens, completion_tokens)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": choice.text},
                    "finish_reason": choice.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def _configure_rocm_hw_queues_from_file(config_path: str | Path) -> None:
    """Set GPU_MAX_HW_QUEUES before load_coop_config() touches HIP."""
    from vllm.v1.coop.worker import configure_rocm_hw_queues

    p = Path(config_path)
    try:
        raw = (
            json.loads(p.read_text())
            if p.suffix.lower() == ".json"
            else yaml.safe_load(p.read_text())
        )
    except Exception:
        return
    if isinstance(raw, dict) and isinstance(raw.get("slots"), list):
        num_slots = len(raw["slots"])
        if num_slots > 1 and raw.get("spatial_mode", "off") not in ("off", False):
            configure_rocm_hw_queues(num_slots)


def serve_coop_config(
    config_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    use_ipc: bool = False,
    api_keys: Sequence[str] | None = None,
    ssl_keyfile: str | None = None,
    ssl_certfile: str | None = None,
    ssl_ca_certs: str | None = None,
    ssl_cert_reqs: int = 0,
    ssl_ciphers: str | None = None,
) -> None:
    """Load a Coop config file and launch its OpenAI-compatible HTTP server."""
    import uvicorn

    _configure_rocm_hw_queues_from_file(config_path)
    config = load_coop_config(config_path)
    engine: Any
    if use_ipc:
        from vllm.v1.coop.ipc_engine import IPCAsyncCoopEngine

        engine = IPCAsyncCoopEngine(config_path, config)
    else:
        engine = AsyncCoopEngine(config)
    app = build_coop_app(engine, manage_lifecycle=True, api_keys=api_keys)
    uvicorn_kwargs: dict[str, Any] = {}
    if ssl_keyfile is not None:
        uvicorn_kwargs["ssl_keyfile"] = ssl_keyfile
    if ssl_certfile is not None:
        uvicorn_kwargs["ssl_certfile"] = ssl_certfile
    if ssl_ca_certs is not None:
        uvicorn_kwargs["ssl_ca_certs"] = ssl_ca_certs
    if ssl_cert_reqs:
        uvicorn_kwargs["ssl_cert_reqs"] = ssl_cert_reqs
    if ssl_ciphers is not None:
        uvicorn_kwargs["ssl_ciphers"] = ssl_ciphers
    uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--coop-ipc", action="store_true", default=False)
    args = parser.parse_args()
    serve_coop_config(
        args.config, host=args.host, port=args.port, use_ipc=args.coop_ipc
    )


if __name__ == "__main__":
    main()
