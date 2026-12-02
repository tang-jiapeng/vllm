# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, TokenizersBackend

from vllm import SamplingParams
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.v1.coop import CoopConfig, CoopOfflineRunner, SlotSpec
from vllm.v1.coop.worker import CoopMultiModelWorker
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_lane_locked,
    is_workspace_manager_initialized,
)

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def tiny_graph_model(tmp_path, monkeypatch):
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


def _make_slot_config(model_path, *, graph: bool, max_num_seqs: int = 2):
    compilation = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=(
            CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE
        ),
        decode_cudagraph_capture_request_sizes=(
            list(range(1, max_num_seqs + 1)) if graph else None
        ),
    )
    return EngineArgs(
        model=str(model_path),
        load_format="dummy",
        dtype="float16",
        max_model_len=64,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=64,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        enforce_eager=not graph,
        async_scheduling=False,
        compilation_config=compilation,
        seed=0,
    ).create_engine_config()


def test_coop_worker_captures_isolated_lanes_for_mixed_and_all_graph_slots(
    tiny_graph_model,
):
    mixed = CoopConfig(
        slots=(
            SlotSpec(
                "graph",
                _make_slot_config(tiny_graph_model, graph=True),
                max_queued_reqs=2,
                static_cache_fraction=0.05,
            ),
            SlotSpec(
                "eager",
                _make_slot_config(tiny_graph_model, graph=False),
                max_queued_reqs=2,
                static_cache_fraction=0.05,
            ),
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
    )
    worker = CoopMultiModelWorker(mixed)
    try:
        graph_slot = worker.slots["graph"]
        eager_slot = worker.slots["eager"]
        assert graph_slot.graph_captured is True
        assert graph_slot.graph_capture_seconds > 0
        assert graph_slot.captured_decode_max_reqs == 2
        assert eager_slot.graph_captured is False
        assert eager_slot.captured_decode_max_reqs == 0
        assert is_workspace_lane_locked(graph_slot.lane_id)
        assert not is_workspace_lane_locked(eager_slot.lane_id)
        assert not current_workspace_manager().all_lanes_locked()
    finally:
        worker.close()

    assert not is_workspace_manager_initialized()


def test_coop_graph_and_async_pipeline_match_eager_across_three_slots(
    tiny_graph_model,
):
    params = SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)
    prompts = {
        "a": [2, 3, 4],
        "b": [4, 3, 2, 5],
        "c": [5, 2, 3, 4, 2],
    }

    def run(*, graph: bool, async_pipeline: bool):
        config = CoopConfig(
            slots=tuple(
                SlotSpec(
                    model_id,
                    _make_slot_config(tiny_graph_model, graph=graph),
                    max_queued_reqs=2,
                    static_cache_fraction=0.05,
                )
                for model_id in ("a", "b", "c")
            ),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            async_pipeline=async_pipeline,
            enable_step_telemetry=True,
        )
        with CoopOfflineRunner(config) as runner:
            for model_id, prompt in prompts.items():
                runner.add_request(model_id, "r1", prompt, params)
            outputs = runner.run_until_complete()
            telemetry = runner.drain_telemetry(wait=True)
        tokens = {
            item.model_id: list(item.output.outputs[0].token_ids) for item in outputs
        }
        return tokens, telemetry

    eager_tokens, eager_steps = run(graph=False, async_pipeline=False)
    pipe_tokens, pipe_steps = run(graph=True, async_pipeline=True)

    assert pipe_tokens == eager_tokens
    assert not any(step.pipelined for step in eager_steps)
    assert any(step.pipelined for step in pipe_steps)

    decode_steps = [
        step
        for step in pipe_steps
        if step.num_decode_reqs > 0 and step.num_prefill_tokens == 0
    ]
    assert len(decode_steps) >= 3
    assert all(step.exec_mode == "full" for step in decode_steps)
    assert all(step.gpu_ms is not None and step.gpu_ms > 0 for step in decode_steps)


def test_coop_async_pipeline_cancels_in_flight_peer_and_closes_cleanly(
    tiny_graph_model,
):
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    config = CoopConfig(
        slots=tuple(
            SlotSpec(
                model_id,
                _make_slot_config(tiny_graph_model, graph=True),
                max_queued_reqs=1,
                static_cache_fraction=0.05,
            )
            for model_id in ("a", "b")
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        async_pipeline=True,
    )
    with CoopOfflineRunner(config) as runner:
        assert runner.has_unfinished_requests() is False
        handle_a = runner.add_request("a", "req", [2, 3, 4], params)
        handle_b = runner.add_request("b", "req", [4, 3, 2], params)
        assert runner.has_unfinished_requests() is True
        # First step finalizes "a" while "b" is already launched in-flight.
        first = runner.step()
        assert len(first) == 1 and first[0].handle == handle_a
        assert "b" in runner._engine._in_flight_models
        assert runner.has_unfinished_requests() is True

        assert runner.cancel(handle_b) is True
        drained = runner.run_until_complete()
        assert runner.has_unfinished_requests() is False
        by_handle = {item.handle: item for item in drained}
        assert by_handle[handle_b].cancelled is True
        assert list(by_handle[handle_b].output.outputs[0].token_ids) == []
        assert by_handle[handle_a].cancelled is False

        # Slot "b" can immediately reuse the same external request ID.
        reused = runner.add_request("b", "req", [2, 3], params)
        # Leave a peer step in-flight to verify early close drains cleanly.
        runner.add_request("a", "early", [2, 3], params)
        runner.step()
        assert reused.external_request_id == "req"

    assert not is_workspace_manager_initialized()


def test_coop_spatial_auto_and_complementary_preserve_outputs(tiny_graph_model):
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    long_prompt = [2, 3, 4, 5] * 4

    def run(spatial_mode: str):
        config = CoopConfig(
            slots=tuple(
                SlotSpec(
                    model_id,
                    _make_slot_config(tiny_graph_model, graph=True),
                    max_queued_reqs=2,
                    static_cache_fraction=0.05,
                )
                for model_id in ("a", "b")
            ),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            async_pipeline=True,
            spatial_mode=spatial_mode,  # type: ignore[arg-type]
            enable_step_telemetry=True,
        )
        with CoopOfflineRunner(config) as runner:
            runner.add_request("a", "r1", [2, 3], params)
            runner.step()
            runner.add_request("b", "r1", long_prompt, params)
            outputs = runner.run_until_complete()
            stats = runner.spatial_stats()
            telemetry = runner.drain_telemetry(wait=True)
        tokens = {
            item.model_id: list(item.output.outputs[0].token_ids) for item in outputs
        }
        return tokens, stats, telemetry

    off_tokens, off_stats, _ = run("off")
    auto_tokens, auto_stats, _ = run("auto")
    comp_tokens, comp_stats, comp_steps = run("complementary")

    assert auto_tokens == off_tokens
    assert comp_tokens == off_tokens
    assert off_stats.enabled is False
    assert auto_stats.probe_serial_ms is not None and auto_stats.probe_serial_ms > 0
    assert (
        auto_stats.probe_concurrent_ms is not None
        and auto_stats.probe_concurrent_ms > 0
    )
    assert comp_stats.enabled is True
    assert comp_stats.overlapped_steps >= 1
    assert all(
        step.gpu_ms is not None and step.gpu_ms > 0
        for step in comp_steps
        if step.num_scheduled_tokens > 0
    )


def test_coop_spatial_serializes_one_token_prefill_tail_graph(tiny_graph_model):
    # A 9-token prompt with max_num_batched_tokens=8 splits into 8 (eager) + 1
    # (decode-graph-eligible tail). That 1-token tail must not overlap a peer
    # Decode Graph sharing the process-global Graph pool.
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)

    def make_cfg(spatial_mode: str) -> CoopConfig:
        slots = []
        for mid in ("a", "b"):
            cfg = _make_slot_config(tiny_graph_model, graph=True)
            cfg.scheduler_config.max_num_batched_tokens = 8
            slots.append(
                SlotSpec(mid, cfg, max_queued_reqs=2, static_cache_fraction=0.05)
            )
        return CoopConfig(
            slots=tuple(slots),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            async_pipeline=True,
            spatial_mode=spatial_mode,  # type: ignore[arg-type]
            enable_step_telemetry=True,
        )

    def run(spatial_mode: str):
        with CoopOfflineRunner(make_cfg(spatial_mode)) as runner:
            runner.add_request("a", "r1", [2, 3], params)
            runner.step()
            runner.add_request("b", "r1", [2, 3, 4, 5, 2, 3, 4, 5, 2], params)
            outputs = runner.run_until_complete()
            steps = runner.drain_telemetry(wait=True)
            stats = runner.spatial_stats()
        tokens = {
            item.model_id: list(item.output.outputs[0].token_ids) for item in outputs
        }
        return tokens, steps, stats

    off_tokens, _, _ = run("off")
    comp_tokens, comp_steps, comp_stats = run("complementary")
    assert comp_tokens == off_tokens
    tail_steps = [
        s for s in comp_steps if s.model_id == "b" and s.num_prefill_tokens == 1
    ]
    assert len(tail_steps) == 1 and tail_steps[0].exec_mode == "full"
    # Only the 8-token eager prefill chunk overlaps slot "a"'s decode; the
    # 1-token Graph-eligible tail must be serialized.
    assert comp_stats.overlapped_steps == 1


def test_coop_per_slot_graph_pool_and_gpu_time_drr_parity(tiny_graph_model):
    params = SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)
    long_prompt = [2, 3, 4, 5] * 4

    def run(pool_mode: str, policy: str, spatial_mode: str):
        config = CoopConfig(
            slots=(
                SlotSpec(
                    "a",
                    _make_slot_config(tiny_graph_model, graph=True),
                    max_queued_reqs=2,
                    static_cache_fraction=0.05,
                    gpu_time_weight=1.0,
                    stream_priority=-1,
                ),
                SlotSpec(
                    "b",
                    _make_slot_config(tiny_graph_model, graph=True),
                    max_queued_reqs=2,
                    static_cache_fraction=0.05,
                    gpu_time_weight=1.0,
                    stream_priority=0,
                ),
            ),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            async_pipeline=True,
            scheduling_policy=policy,  # type: ignore[arg-type]
            graph_pool_mode=pool_mode,  # type: ignore[arg-type]
            spatial_mode=spatial_mode,  # type: ignore[arg-type]
            peer_aware_chunk_tokens=8,
        )
        with CoopOfflineRunner(config) as runner:
            worker = runner._engine._worker
            pool_a = worker.slots["a"].graph_pool
            pool_b = worker.slots["b"].graph_pool
            if pool_mode == "per_slot":
                assert pool_a is not None and pool_b is not None
                assert pool_a != pool_b
                mgr_a = worker.slots["a"].model_runner.cudagraph_manager
                mgr_b = worker.slots["b"].model_runner.cudagraph_manager
                assert mgr_a is not None and mgr_a.pool == pool_a
                assert mgr_b is not None and mgr_b.pool == pool_b
            runner.add_request("a", "r1", [2, 3], params)
            runner.add_request("b", "r1", long_prompt, params)
            outputs = runner.run_until_complete()
            stats = runner.spatial_stats()
        tokens = {
            item.model_id: list(item.output.outputs[0].token_ids) for item in outputs
        }
        return tokens, stats

    base_tokens, _ = run("shared", "round_robin", "off")
    per_slot_tokens, stats = run("per_slot", "gpu_time_drr", "concurrent")
    assert per_slot_tokens == base_tokens
    assert stats.graph_pool_mode == "per_slot"
    assert stats.enabled is True
    assert stats.overlapped_steps >= 1


def test_coop_torch_compile_full_and_piecewise_parity(tiny_graph_model):
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    long_prompt = [2, 3, 4, 5] * 4

    def make_compiled_slot(model_id: str) -> SlotSpec:
        cfg = EngineArgs(
            model=str(tiny_graph_model),
            dtype="float16",
            enforce_eager=False,
            load_format="dummy",
            max_model_len=64,
            max_num_seqs=2,
            max_num_batched_tokens=64,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enable_extensible_kv_cache=False,
            async_scheduling=False,
            skip_tokenizer_init=True,
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            ),
        ).create_engine_config()
        return SlotSpec(model_id, cfg, max_queued_reqs=2, static_cache_fraction=0.05)

    eager_cfg = CoopConfig(
        slots=tuple(
            SlotSpec(
                mid,
                _make_slot_config(tiny_graph_model, graph=True),
                max_queued_reqs=2,
                static_cache_fraction=0.05,
            )
            for mid in ("a", "b")
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        async_pipeline=True,
    )
    with CoopOfflineRunner(eager_cfg) as ref_runner:
        ref_runner.add_request("a", "r1", [2, 3], params)
        ref_runner.add_request("b", "r1", long_prompt, params)
        ref_tokens = {
            item.model_id: list(item.output.outputs[0].token_ids)
            for item in ref_runner.run_until_complete()
        }

    compiled_cfg = CoopConfig(
        slots=(make_compiled_slot("a"), make_compiled_slot("b")),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        async_pipeline=True,
        graph_pool_mode="per_slot",
        spatial_mode="concurrent",
    )
    with CoopOfflineRunner(compiled_cfg) as runner:
        worker = runner._engine._worker
        assert worker.slots["a"].has_piecewise_graphs is True
        assert worker.slots["b"].has_piecewise_graphs is True
        assert worker.slots["a"].graph_pool != worker.slots["b"].graph_pool
        runner.add_request("a", "r1", [2, 3], params)
        runner.add_request("b", "r1", long_prompt, params)
        compiled_tokens = {
            item.model_id: list(item.output.outputs[0].token_ids)
            for item in runner.run_until_complete()
        }
    assert compiled_tokens == ref_tokens
