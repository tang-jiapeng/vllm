# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, TokenizersBackend

from vllm import SamplingParams
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.coop import CoopConfig, CoopOfflineRunner, SlotSpec
from vllm.v1.coop.slot import SlotState

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def tiny_elastic_model(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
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


def _slot_cfg(model_path, *, max_num_seqs: int = 4, max_model_len: int = 256):
    compilation = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=list(range(1, max_num_seqs + 1)),
    )
    return EngineArgs(
        model=str(model_path),
        load_format="dummy",
        dtype="float16",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        enforce_eager=False,
        async_scheduling=False,
        compilation_config=compilation,
        seed=0,
    ).create_engine_config()


def _graph_ids(runner: CoopOfflineRunner, model_id: str) -> tuple[int, ...]:
    manager = runner._engine._worker.slots[model_id].model_runner.cudagraph_manager
    assert manager is not None
    return tuple(id(graph) for graph in manager.graphs.values())


def _kv_ptrs(runner: CoopOfflineRunner, model_id: str) -> tuple[int, ...]:
    return tuple(
        t.data_ptr()
        for t in runner._engine._worker.slots[model_id].model_runner.kv_caches
    )


def _skip_unless_vmm() -> None:
    if (reason := vmm_unavailable_reason()) is not None:
        pytest.skip(f"VMM unavailable: {reason}")


def test_vmm_idle_reclaim_grow_and_wake_preserves_graph(tiny_elastic_model):
    _skip_unless_vmm()
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    config = CoopConfig(
        slots=tuple(
            SlotSpec(
                mid,
                _slot_cfg(tiny_elastic_model),
                max_queued_reqs=4,
            )
            for mid in ("a", "b")
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        elastic_mode="idle_reclaim",
        elastic_backend="vmm",
        reclaim_idle_after_ms=60_000.0,
    )
    with CoopOfflineRunner(config) as runner:
        controller = runner._engine._memory_controller
        assert controller is not None
        assert runner.elastic_stats().active_backend == "vmm"

        graphs_b = _graph_ids(runner, "b")
        ptrs_b = _kv_ptrs(runner, "b")
        slot_a = runner._engine.slots["a"]
        slot_b = runner._engine.slots["b"]
        initial_a = runner.memory_ledger().slot_bytes["a"]

        freed = controller.reclaim(slot_b)
        assert freed > 0
        assert (
            runner._engine._worker.slots["b"].memory.state is SlotState.IDLE_RECLAIMED
        )
        assert controller.extend(slot_a) > 0
        assert runner.memory_ledger().slot_bytes["a"] > initial_a

        # Insufficient budget fails cleanly back to IDLE_RECLAIMED.
        with pytest.raises(ValueError, match="committed KV blocks"):
            controller.rehydrate(slot_b, budget=1)
        assert (
            runner._engine._worker.slots["b"].memory.state is SlotState.IDLE_RECLAIMED
        )

        # Explicit wake ignores reclaim_idle_after_ms for a zero-request peer.
        handle_b = runner.add_request("b", "wake", [2, 3, 4], params)
        assert runner._engine._worker.slots["b"].memory.state is SlotState.SERVING
        assert _graph_ids(runner, "b") == graphs_b
        assert _kv_ptrs(runner, "b") == ptrs_b
        (result,) = runner.run_until_complete()
        assert result.handle == handle_b
        assert len(result.output.outputs[0].token_ids) == 4


def test_shared_vmm_active_tail_borrowing_across_three_active_slots(
    tiny_elastic_model,
):
    _skip_unless_vmm()
    # Configure 3 active slots where "b" and "c" hold unused tail granules
    # while running live short requests, and "a" borrows those granules live.
    params_short = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    params_long = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    long_prompt = [2, 3, 4, 5] * 32  # 128 tokens = 8 blocks per request

    def run(*, elastic_mode: str, async_pipeline: bool):
        config = CoopConfig(
            slots=tuple(
                SlotSpec(
                    mid,
                    _slot_cfg(tiny_elastic_model, max_num_seqs=4, max_model_len=256),
                    max_queued_reqs=4,
                    static_cache_fraction=0.10 if mid == "a" else 0.45,
                )
                for mid in ("a", "b", "c")
            ),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            async_pipeline=async_pipeline,
            elastic_mode=elastic_mode,  # type: ignore[arg-type]
            elastic_backend="vmm" if elastic_mode != "static" else "auto",
            active_shrink_headroom_blocks=2,
        )
        with CoopOfflineRunner(config) as runner:
            graphs_before = {mid: _graph_ids(runner, mid) for mid in ("a", "b", "c")}
            ptrs_before = {mid: _kv_ptrs(runner, mid) for mid in ("a", "b", "c")}

            # Keep all 3 slots simultaneously active (0 idle slots!).
            runner.add_request("b", "live_b", [2, 3, 4], params_short)
            runner.add_request("c", "live_c", [4, 3, 2], params_short)
            for i in range(4):
                runner.add_request("a", f"burst_{i}", long_prompt, params_long)

            # Force active tail shrinking explicitly on a live donor slot and
            # verify live prefix outputs remain bit-exact and Graphs stay valid.
            if elastic_mode == "shared_vmm":
                runner.step()
                controller = runner._engine._memory_controller
                assert controller is not None
                freed_b = controller.shrink_active(runner._engine.slots["b"])
                freed_c = controller.shrink_active(runner._engine.slots["c"])
                assert freed_b > 0 or freed_c > 0
                assert controller.extend(runner._engine.slots["a"]) > 0

            outputs = runner.run_until_complete()
            stats = runner.elastic_stats()
            for mid in ("a", "b", "c"):
                assert _graph_ids(runner, mid) == graphs_before[mid]
                assert _kv_ptrs(runner, mid) == ptrs_before[mid]
            tokens = {
                (item.model_id, item.request_id): list(item.output.outputs[0].token_ids)
                for item in outputs
            }
            return tokens, stats

    static_tokens, _ = run(elastic_mode="static", async_pipeline=False)
    shared_tokens, shared_stats = run(elastic_mode="shared_vmm", async_pipeline=True)

    assert shared_tokens == static_tokens
    assert shared_stats.active_backend == "vmm"
    assert shared_stats.active_shrink_count >= 1
    assert shared_stats.reclaim_count == 0


def test_rebuild_fallback_preserves_peer_graph_and_generation(tiny_elastic_model):
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    config = CoopConfig(
        slots=tuple(
            SlotSpec(mid, _slot_cfg(tiny_elastic_model), max_queued_reqs=2)
            for mid in ("a", "b")
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        elastic_mode="idle_reclaim",
        elastic_backend="rebuild",
    )
    with CoopOfflineRunner(config) as runner:
        controller = runner._engine._memory_controller
        assert controller is not None
        assert runner.elastic_stats().active_backend == "rebuild"

        graphs_a = _graph_ids(runner, "a")
        slot_b = runner._engine.slots["b"]
        assert controller.reclaim(slot_b) > 0
        assert _graph_ids(runner, "a") == graphs_a

        handle_b = runner.add_request("b", "wake", [2, 3, 4], params)
        assert handle_b.slot_generation == 1
        assert _graph_ids(runner, "a") == graphs_a
        (result,) = runner.run_until_complete()
        assert result.handle == handle_b
        assert len(result.output.outputs[0].token_ids) == 4


def test_vmm_partial_unmap_failure_keeps_tail_pinned_and_fails_engine(
    tiny_elastic_model,
):
    _skip_unless_vmm()
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    config = CoopConfig(
        slots=tuple(
            SlotSpec(
                mid,
                _slot_cfg(tiny_elastic_model),
                max_queued_reqs=2,
                static_cache_fraction=0.5,
            )
            for mid in ("a", "b")
        ),
        device_soft_limit_bytes=2 << 30,
        safety_margin_bytes=128 << 20,
        elastic_mode="shared_vmm",
        elastic_backend="vmm",
        active_shrink_headroom_blocks=1,
    )
    with CoopOfflineRunner(config) as runner:
        controller = runner._engine._memory_controller
        assert controller is not None
        slot_a = runner._engine.slots["a"]
        slot_b = runner._engine.slots["b"]
        gate_a = slot_a.committed_block_gate
        assert gate_a is not None
        old_committed = gate_a.committed_blocks

        # Put "b" into IDLE_RECLAIMED and consume budget on "a" so wake("b")
        # must actively shrink "a".
        controller.reclaim(slot_b)
        controller.extend(slot_a)
        runner.add_request("a", "live", [2, 3, 4], params)
        runner.step()

        buf_a = runner._engine._worker.slots["a"].model_runner.extensible_kv_cache
        assert buf_a is not None
        real_driver = buf_a.buffer._buffer._driver
        calls = 0

        class _FailSecondUnmap:
            def __getattr__(self, name):
                return getattr(real_driver, name)

            def unmap(self, ptr: int, size: int) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated unmap failure")
                real_driver.unmap(ptr, size)

        buf_a.buffer._buffer._driver = _FailSecondUnmap()
        try:
            with pytest.raises(RuntimeError, match="simulated unmap failure"):
                runner.add_request("b", "wake", [2, 3], params)
            # Tail blocks were NOT re-opened and the engine failed fast.
            assert gate_a.committed_blocks < old_committed
            assert runner._engine.failed is True
        finally:
            buf_a.buffer._buffer._driver = real_driver


def test_vmm_prefix_caching_compaction_and_weight_offload_parity(
    tiny_elastic_model,
):
    _skip_unless_vmm()
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    shared_prompt = [2, 3, 4, 5] * 8  # 32 tokens = 2 blocks

    def make_cfg(
        *,
        elastic_mode: str,
        enable_prefix: bool,
        compaction: bool,
        weight_elasticity: str,
    ) -> CoopConfig:
        slots = []
        for mid in ("a", "b"):
            cfg = _slot_cfg(tiny_elastic_model)
            cfg.cache_config.enable_prefix_caching = enable_prefix
            slots.append(
                SlotSpec(
                    mid,
                    cfg,
                    max_queued_reqs=16,
                    static_cache_fraction=0.5,
                )
            )
        return CoopConfig(
            slots=tuple(slots),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
            elastic_mode=elastic_mode,  # type: ignore[arg-type]
            elastic_backend="vmm" if elastic_mode != "static" else "auto",
            active_shrink_headroom_blocks=1,
            vmm_tail_compaction=compaction,
            weight_elasticity=weight_elasticity,  # type: ignore[arg-type]
            offload_weights_after_ms=10_000.0,
        )

    with CoopOfflineRunner(
        make_cfg(
            elastic_mode="static",
            enable_prefix=False,
            compaction=False,
            weight_elasticity="resident",
        )
    ) as baseline:
        baseline.add_request("a", "ref-a", shared_prompt, params)
        baseline.add_request("b", "ref-b", shared_prompt, params)
        ref_out = {
            item.model_id: list(item.output.outputs[0].token_ids)
            for item in baseline.run_until_complete()
        }

    with CoopOfflineRunner(
        make_cfg(
            elastic_mode="shared_vmm",
            enable_prefix=True,
            compaction=True,
            weight_elasticity="sleep_cpu",
        )
    ) as runner:
        controller = runner._engine._memory_controller
        assert controller is not None
        slot_a = runner._engine.slots["a"]
        slot_b = runner._engine.slots["b"]
        gate_a = slot_a.committed_block_gate
        assert gate_a is not None

        # 1. Reclaim idle "b" and offload its weights to CPU; verify ledger credit
        # and verify shared buffers remain intact on peer slot "a".
        avail_before_reclaim = runner.memory_ledger().available_cache_bytes
        controller.reclaim(slot_b)
        avail_after_reclaim = runner.memory_ledger().available_cache_bytes
        freed_weights = controller.offload_weights(slot_b)
        assert freed_weights > 0
        assert (
            runner.memory_ledger().available_cache_bytes
            == avail_after_reclaim + freed_weights
        )
        assert runner.elastic_stats().weight_offload_count == 1
        model_a = runner._engine._worker.slots["a"].model_runner.model
        assert all(b.numel() > 0 for b in model_a.buffers() if b.device.type == "cuda")

        # Verify soft-limit wake failure rolls back atomically so retry succeeds.
        with pytest.raises(ValueError, match="soft limit"):
            runner._engine._worker.wake_slot_weights("b", limit=1)
        assert (
            runner._engine._worker.slots["b"].memory.state
            is SlotState.WEIGHTS_OFFLOADED
        )
        assert runner._engine._worker.slots["b"].memory.offloaded_weight_bytes == (
            freed_weights
        )

        # Grow slot "a" across multiple VMM granules so we can pin a tail block.
        controller.extend(slot_a)
        cache_a = runner._engine._worker.slots["a"].model_runner.extensible_kv_cache
        assert cache_a is not None
        min_bytes = cache_a.physical_bytes_for(cache_a.min_committed_blocks + 3)
        assert cache_a.physical_bytes > min_bytes

        # 2. Fragment by allocating a live request on high-index blocks while
        # freeing low-index blocks; verify zero-temp-buffer GPU compaction.
        pool_a = slot_a.scheduler.kv_cache_manager.block_pool
        boundary = cache_a.blocks_within(min_bytes)
        low_free = [b for b in pool_a.blocks[1:boundary] if b.ref_cnt == 0]
        pool_a.touch(low_free)
        h_frag = runner.add_request("a", "frag", shared_prompt, params)
        runner.step()  # prefills into high-index blocks
        pool_a.free_blocks(low_free)

        freed_vmm = controller.shrink_active(slot_a)
        assert freed_vmm > 0
        assert runner.elastic_stats().compaction_count >= 1
        assert runner.elastic_stats().compacted_blocks >= 1
        compacted_out = {
            item.handle: list(item.output.outputs[0].token_ids)
            for item in runner.run_until_complete()
        }
        assert compacted_out[h_frag] == ref_out["a"]

        # 3. Run two identical-prefix requests on "a" to assert actual prefix
        # cache hits, and wake offloaded slot "b" on retry with exact parity.
        h_a1 = runner.add_request("a", "prefix-seed", shared_prompt, params)
        seed_out = {
            item.handle: list(item.output.outputs[0].token_ids)
            for item in runner.run_until_complete()
        }
        assert seed_out[h_a1] == ref_out["a"]
        assert len(pool_a.cached_block_hash_to_block) >= 2

        h_a2 = runner.add_request("a", "prefix-hit", shared_prompt, params)
        req_a2 = slot_a.scheduler.requests[h_a2.internal_request_id]
        computed_blocks, num_computed, *_ = (
            slot_a.scheduler.kv_cache_manager.get_computed_blocks(req_a2)
        )
        assert num_computed >= 16 and len(computed_blocks.blocks[0]) >= 1

        h_b = runner.add_request("b", "wake-weights", shared_prompt, params)
        assert runner.elastic_stats().weight_wake_count == 1
        assert avail_before_reclaim >= 0
        final_out = {
            item.handle: list(item.output.outputs[0].token_ids)
            for item in runner.run_until_complete()
        }
        assert final_out[h_a2] == ref_out["a"]
        assert final_out[h_b] == ref_out["b"]
