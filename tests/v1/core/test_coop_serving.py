# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json

import httpx
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, TokenizersBackend

from vllm import SamplingParams
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.coop import AsyncCoopEngine, CoopConfig, SlotSpec
from vllm.v1.coop.async_engine import CoopQueueFullError, _resolve_admit
from vllm.v1.coop.serving import build_coop_app, load_coop_config
from vllm.v1.coop.slot import RequestHandle

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def tiny_serving_model(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "answer": 4}
    vocab.update({f"token{i}": i for i in range(5, 64)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.WordPiece()
    TokenizersBackend(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    return tmp_path


def _make_serving_config(model_path):
    compilation = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=[1, 2],
    )
    slots = tuple(
        SlotSpec(
            mid,
            EngineArgs(
                model=str(model_path),
                load_format="dummy",
                dtype="float16",
                max_model_len=64,
                max_num_seqs=2,
                max_num_batched_tokens=64,
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                enable_extensible_kv_cache=False,
                enforce_eager=False,
                async_scheduling=False,
                compilation_config=compilation,
                seed=0,
            ).create_engine_config(),
            max_queued_reqs=4,
            static_cache_fraction=0.05,
        )
        for mid in ("model-a", "model-b")
    )
    return CoopConfig(
        slots=slots,
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        async_pipeline=True,
        spatial_mode="auto",
    )


def test_async_coop_engine_streams_concurrent_models_and_cancels(tiny_serving_model):
    async def run() -> None:
        config = _make_serving_config(tiny_serving_model)
        params = SamplingParams(
            temperature=0.0,
            max_tokens=5,
            ignore_eos=True,
            output_kind=RequestOutputKind.DELTA,
        )
        async with AsyncCoopEngine(config) as engine:
            assert engine.model_ids == ("model-a", "model-b")

            async def collect(model_id: str, prompt: list[int]) -> list[int]:
                tokens: list[int] = []
                async for chunk in engine.generate(model_id, prompt, params):
                    tokens.extend(chunk.outputs[0].token_ids)
                return tokens

            toks_a, toks_b = await asyncio.gather(
                collect("model-a", [2, 3, 4]),
                collect("model-b", [4, 3, 2]),
            )
            assert len(toks_a) == 5 and len(toks_b) == 5

            # Disconnect mid-stream cancels cleanly without blocking subsequent work.
            stream = engine.generate("model-a", [2, 3], params)
            first = await anext(stream)
            assert len(first.outputs[0].token_ids) >= 1
            await stream.aclose()

            follow_up = await collect("model-a", [2, 3, 4])
            assert follow_up == toks_a
            ledger = await engine.memory_ledger()
            assert set(ledger.slot_bytes) == {"model-a", "model-b"}
            spatial = await engine.spatial_stats()
            assert spatial.configured_mode == "auto"

    asyncio.run(run())


def test_coop_http_serving_routes_models_and_loads_config(tiny_serving_model, tmp_path):
    cfg_file = tmp_path / "coop.json"
    cfg_file.write_text(
        json.dumps(
            {
                "device_soft_limit_bytes": 2 << 30,
                "safety_margin_bytes": 128 << 20,
                "async_pipeline": True,
                "elastic_mode": "static",
                "spatial_mode": "off",
                "slots": [
                    {
                        "model_id": mid,
                        "model": str(tiny_serving_model),
                        "max_queued_reqs": 4,
                        "static_cache_fraction": 0.05,
                        "cudagraph_decode_only": True,
                        "engine_args": {
                            "load_format": "dummy",
                            "dtype": "float16",
                            "max_model_len": 64,
                            "max_num_seqs": 2,
                            "max_num_batched_tokens": 64,
                            "seed": 0,
                        },
                    }
                    for mid in ("model-a", "model-b")
                ],
            }
        )
    )
    config = load_coop_config(cfg_file)

    async def run() -> None:
        async with AsyncCoopEngine(config) as engine:
            app = build_coop_app(engine)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                models_resp = await client.get("/v1/models")
                assert models_resp.status_code == 200
                assert [m["id"] for m in models_resp.json()["data"]] == [
                    "model-a",
                    "model-b",
                ]

                missing = await client.post(
                    "/v1/completions", json={"model": "nope", "prompt": "hello"}
                )
                assert missing.status_code == 404
                assert "error" in missing.json()

                # Unsupported OpenAI fields are rejected instead of ignored.
                extra = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "model-a",
                        "messages": [{"role": "user", "content": "hello"}],
                        "n": 2,
                    },
                )
                assert extra.status_code == 422

                # Invalid SamplingParams (e.g. empty stop string) return 400.
                bad_stop = await client.post(
                    "/v1/completions",
                    json={
                        "model": "model-a",
                        "prompt": "hello",
                        "stop": [""],
                    },
                )
                assert bad_stop.status_code == 400
                assert "error" in bad_stop.json()

                resp_a, resp_b = await asyncio.gather(
                    client.post(
                        "/v1/completions",
                        json={
                            "model": "model-a",
                            "prompt": "hello world",
                            "max_tokens": 4,
                            "ignore_eos": True,
                        },
                    ),
                    client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "model-b",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_completion_tokens": 3,
                            "ignore_eos": True,
                        },
                    ),
                )
                assert resp_a.status_code == 200
                assert resp_a.json()["usage"]["completion_tokens"] == 4
                assert resp_b.status_code == 200
                assert resp_b.json()["usage"]["completion_tokens"] == 3

                sse_resp = await client.post(
                    "/v1/completions",
                    json={
                        "model": "model-a",
                        "prompt": "hello",
                        "max_tokens": 3,
                        "ignore_eos": True,
                        "stream": True,
                    },
                )
                assert sse_resp.status_code == 200
                assert "data: [DONE]" in sse_resp.text

                stats_resp = await client.get("/v1/coop/stats")
                assert stats_resp.status_code == 200
                assert set(stats_resp.json()["memory_ledger"]["slot_bytes"]) == {
                    "model-a",
                    "model-b",
                }

                metrics_resp = await client.get("/metrics")
                assert metrics_resp.status_code == 200
                assert "text/plain" in metrics_resp.headers["content-type"]
                assert 'vllm_coop_slot_kv_bytes{model="model-a"}' in metrics_resp.text
                # Both the JSON (4 tok) and SSE (3 tok) completions are counted.
                assert (
                    'vllm_coop_requests_total{model="model-a"} 2' in metrics_resp.text
                )
                assert (
                    'vllm_coop_completion_tokens_total{model="model-a"} 7'
                    in metrics_resp.text
                )
                assert "vllm_coop_vmm_compactions_total" in metrics_resp.text
                assert "vllm_coop_spatial_ooo_completions_total" in metrics_resp.text

                # Verify zero-copy intra-process CoopPipeline over AsyncCoopEngine,
                # including DELTA params normalized to FINAL_ONLY so text isn't cut.
                from vllm.sampling_params import RequestOutputKind
                from vllm.v1.coop import CoopPipeline, PipelineStage

                pipeline = CoopPipeline(
                    [
                        PipelineStage(
                            "model-a",
                            SamplingParams(
                                temperature=0.0,
                                max_tokens=3,
                                ignore_eos=True,
                                output_kind=RequestOutputKind.DELTA,
                            ),
                        ),
                        PipelineStage(
                            "model-b",
                            SamplingParams(
                                temperature=0.0, max_tokens=2, ignore_eos=True
                            ),
                        ),
                    ]
                )
                pipe_res = await pipeline.arun(engine, "hello")
                assert len(pipe_res.stages) == 2
                assert len(pipe_res.stages[0].output.outputs[0].token_ids) == 3
                assert len(pipe_res.final_output.outputs[0].token_ids) == 2

    asyncio.run(run())


@pytest.mark.cpu_test
def test_vllm_serve_cli_forwards_auth_tls_and_rejects_unsupported_flags(monkeypatch):
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.coop import serving

    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    ServeSubcommand().subparser_init(subparsers)

    captured: dict[str, object] = {}

    def fake_serve(config_path, **kwargs):
        captured["config_path"] = config_path
        captured.update(kwargs)

    monkeypatch.setattr(serving, "serve_coop_config", fake_serve)
    parsed = parser.parse_args(
        [
            "serve",
            "--coop-config",
            "coop.yaml",
            "--port",
            "9000",
            "--api-key",
            "secret-key",
            "--ssl-certfile",
            "cert.pem",
            "--ssl-keyfile",
            "key.pem",
        ]
    )
    ServeSubcommand.cmd(parsed)
    assert captured["config_path"] == "coop.yaml"
    assert captured["port"] == 9000
    assert captured["api_keys"] == ["secret-key"]
    assert captured["ssl_certfile"] == "cert.pem"
    assert captured["ssl_keyfile"] == "key.pem"

    bad = parser.parse_args(["serve", "--coop-config", "coop.yaml", "--headless"])
    with pytest.raises(ValueError, match="--headless"):
        ServeSubcommand.cmd(bad)


@pytest.mark.cpu_test
def test_coop_pipeline_rejects_incomplete_or_aborted_stage():
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.v1.coop import CoopPipeline, PipelineStage

    class _PartialAsyncEngine:
        async def generate(self, model_id, prompt, params, *, request_id=None):
            yield RequestOutput(
                request_id=request_id or "r",
                prompt="hi",
                prompt_token_ids=[1],
                prompt_logprobs=None,
                outputs=[CompletionOutput(0, "partial", [2], None, None)],
                finished=False,
            )

    downstream_called = False

    def should_not_run(out):
        nonlocal downstream_called
        downstream_called = True
        return out.outputs[0].text

    pipeline = CoopPipeline(
        [
            PipelineStage("a", SamplingParams(max_tokens=2), transform=should_not_run),
            PipelineStage("b", SamplingParams(max_tokens=2)),
        ]
    )
    with pytest.raises(RuntimeError, match="cancelled or did not finish"):
        asyncio.run(pipeline.arun(_PartialAsyncEngine(), "hi"))  # type: ignore[arg-type]
    assert downstream_called is False


@pytest.mark.cpu_test
def test_load_coop_config_validates_cudagraph_mode(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        """
device_soft_limit_gib: 8
slots:
  - model_id: a
    model: dummy
    torch_compile: true
    cudagraph_mode: not_a_real_mode
"""
    )
    with pytest.raises(ValueError, match="unknown cudagraph_mode"):
        load_coop_config(bad_yaml)


@pytest.mark.cpu_test
def test_async_coop_engine_cancels_resolved_admit_and_enforces_backpressure():
    class _FakeSlot:
        model_id = "a"

    class _FakeConfig:
        slots = (_FakeSlot(),)

    class _FakeRunner:
        def __init__(self) -> None:
            self.cancelled: list[RequestHandle] = []

        def cancel(self, handle: RequestHandle) -> bool:
            self.cancelled.append(handle)
            return True

    async def run() -> None:
        engine = AsyncCoopEngine(_FakeConfig(), max_pending_commands=1)  # type: ignore[arg-type]
        runner = _FakeRunner()
        engine._runner = runner  # type: ignore[assignment]
        engine._accepting = True

        params = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        gen = engine.generate("a", "hello", params)
        task = asyncio.create_task(anext(gen))
        await asyncio.sleep(0)

        # Second command exceeds max_pending_commands=1.
        with pytest.raises(CoopQueueFullError):
            await anext(engine.generate("a", "second", params))

        # Resolve admission and immediately cancel task before it resumes.
        cmd = engine._commands.get_nowait()
        handle = RequestHandle("a", 0, "ext", "int")
        _resolve_admit(cmd.admit_future, handle, runner, engine._wakeup)  # type: ignore[union-attr,arg-type]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert runner.cancelled == [handle]

        # Closing transitions _accepting=False so new enqueues fail immediately.
        engine._accepting = False
        engine._stop.set()
        with pytest.raises(RuntimeError, match="closed"):
            await anext(engine.generate("a", "after", params))

    asyncio.run(run())


@pytest.mark.cpu_test
def test_async_coop_engine_render_cancel_backpressure_and_typed_mm_schema():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event as ThreadEvent
    from types import SimpleNamespace

    from pydantic import ValidationError

    from vllm.v1.coop.serving import _ChatCompletionRequest

    class _FakeSlot:
        model_id = "vlm"

    class _FakeConfig:
        slots = (_FakeSlot(),)

    started = ThreadEvent()
    release = ThreadEvent()
    executor = ThreadPoolExecutor(max_workers=1)

    class _BlockingRenderer:
        tokenizer = None
        _mm_executor = executor

        def render_chat(self, conversations, chat_params):
            started.set()
            release.wait(timeout=5)
            return conversations, [{"type": "multimodal", "prompt_token_ids": [1, 2]}]

    async def run() -> None:
        engine = AsyncCoopEngine(
            _FakeConfig(),  # type: ignore[arg-type]
            max_concurrent_renders=1,
        )
        engine._renderers = {
            "vlm": (
                _BlockingRenderer(),
                SimpleNamespace(supports_multimodal_inputs=True),
            )
        }
        engine._accepting = True

        valid_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,AA==",
                            "detail": "low",
                        },
                    },
                    {"type": "text", "text": "describe"},
                ],
            }
        ]
        parsed = _ChatCompletionRequest(model="vlm", messages=valid_messages)
        assert isinstance(parsed.messages[0].content, list)

        # Malformed multimodal part is rejected by typed schema (HTTP 422).
        with pytest.raises(ValidationError):
            _ChatCompletionRequest(
                model="vlm",
                messages=[{"role": "user", "content": [{"type": "image_url", "x": 1}]}],
            )

        # Start one render, verify backpressure rejects a 2nd concurrent render,
        # and verify cancellation keeps _active_renders=1 until worker exits.
        task = asyncio.create_task(engine.render_chat("vlm", valid_messages))
        await asyncio.to_thread(started.wait, 5)
        assert engine._commands.empty()
        with pytest.raises(CoopQueueFullError):
            await engine.render_chat("vlm", valid_messages)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Worker thread is still blocked; _active_renders must not drop early.
        assert engine._active_renders == 1
        release.set()
        await asyncio.to_thread(executor.shutdown, True)
        assert engine._active_renders == 0

    try:
        asyncio.run(run())
    finally:
        release.set()
        executor.shutdown(wait=True)
