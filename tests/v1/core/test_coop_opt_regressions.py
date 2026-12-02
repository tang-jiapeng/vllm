# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Coop optimizations (C1-C6 and PR review fixes)."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, TokenizersBackend

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.coop import (
    AsyncCoopEngine,
    CoopConfig,
    CoopOfflineRunner,
    IPCAsyncCoopEngine,
    SlotSpec,
)
from vllm.v1.coop.serving import load_coop_config

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def tiny_llama_dir(tmp_path: Path) -> Path:
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3, "answer": 4}
    vocab.update({f"token{i}": i for i in range(5, 64)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece()
    TokenizersBackend(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)
    return tmp_path


def _soft_limit_bytes(headroom_gib: int = 4) -> int:
    free, total = torch.accelerator.get_memory_info()
    return int(total - free + (headroom_gib << 30))


def _make_slot(
    model_dir: Path,
    model_id: str,
    *,
    async_scheduling: bool = True,
    max_num_seqs: int = 2,
) -> SlotSpec:
    cfg = EngineArgs(
        model=str(model_dir),
        load_format="dummy",
        dtype="float16",
        max_model_len=64,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=64,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        enforce_eager=True,
        async_scheduling=async_scheduling,
    ).create_engine_config()
    return SlotSpec(model_id, cfg, max_queued_reqs=8)


def test_working_set_coarse_vmm_exposes_full_mapped_chunk_blocks(
    tiny_llama_dir: Path,
):
    """P0-1 regression: CommittedBlockGate must not hide already-mapped blocks."""
    cfg = CoopConfig(
        slots=(
            _make_slot(tiny_llama_dir, "a", async_scheduling=True),
            _make_slot(tiny_llama_dir, "b", async_scheduling=True),
        ),
        device_soft_limit_bytes=_soft_limit_bytes(5),
        safety_margin_bytes=256 << 20,
        async_pipeline=True,
        elastic_mode="shared_vmm",
        spatial_mode="concurrent",
        initial_kv_mode="working_set",
        vmm_chunk_bytes=16 << 20,
    )
    with CoopOfflineRunner(cfg) as runner:
        for mid, slot in runner._engine.slots.items():
            gate = slot.committed_block_gate
            assert gate is not None
            cache = runner._engine._worker.slots[mid].model_runner.extensible_kv_cache
            assert cache is not None
            # Every block backed by the committed physical chunks must be unlocked.
            max_backed = cache.blocks_within(cache.physical_bytes)
            assert gate.committed_blocks == max_backed
            assert cache.num_committed_blocks == max_backed


def test_async_scheduler_depth2_cancel_terminates_promptly(tiny_llama_dir: Path):
    """P0-2 regression: client cancel() must work under AsyncScheduler(depth=2)."""
    cfg = CoopConfig(
        slots=(
            _make_slot(tiny_llama_dir, "a", async_scheduling=True),
            _make_slot(tiny_llama_dir, "b", async_scheduling=True),
        ),
        device_soft_limit_bytes=_soft_limit_bytes(4),
        safety_margin_bytes=256 << 20,
        async_pipeline=True,
        elastic_mode="shared_vmm",
        spatial_mode="concurrent",
        initial_kv_mode="working_set",
    )

    async def _run() -> tuple[int, int]:
        async with AsyncCoopEngine(cfg) as engine:
            long_sp = SamplingParams(
                temperature=0.0,
                max_tokens=48,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )
            short_sp = SamplingParams(
                temperature=0.0,
                max_tokens=10,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )

            async def cancel_early() -> int:
                got = 0
                async for out in engine.generate("a", [2, 3, 4], long_sp):
                    got += len(out.outputs[0].token_ids)
                    if got >= 3:
                        break
                return got

            async def run_peer() -> int:
                got = 0
                async for out in engine.generate("b", [2, 3, 4], short_sp):
                    got += len(out.outputs[0].token_ids)
                return got

            got_a, got_b = await asyncio.gather(cancel_early(), run_peer())
            # Give owner loop a brief moment to process cancel and drain slot a.
            await asyncio.sleep(0.2)
            unfinished = await engine._run_query(lambda r: r.has_unfinished_requests())
            assert not unfinished
            return got_a, got_b

    got_a, got_b = asyncio.run(_run())
    assert 3 <= got_a <= 6
    assert got_b == 10


def test_three_slots_depth2_and_non_pipelined_no_starvation(tiny_llama_dir: Path):
    """P0-3 regression: N > max_concurrent_slots and async_pipeline=False."""
    # Case 1: 3 slots with max_concurrent_slots=2 and async_scheduling=True.
    cfg_3 = CoopConfig(
        slots=(
            _make_slot(tiny_llama_dir, "a", async_scheduling=True),
            _make_slot(tiny_llama_dir, "b", async_scheduling=True),
            _make_slot(tiny_llama_dir, "c", async_scheduling=True),
        ),
        device_soft_limit_bytes=_soft_limit_bytes(5),
        safety_margin_bytes=256 << 20,
        async_pipeline=True,
        max_concurrent_slots=2,
        elastic_mode="shared_vmm",
        spatial_mode="concurrent",
    )
    sp = SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True)
    with CoopOfflineRunner(cfg_3) as runner:
        for mid in ("a", "b", "c"):
            runner.add_request(mid, "r1", [2, 3, 4], sp)
        finished = {
            o.model_id: len(o.output.outputs[0].token_ids)
            for o in runner.run_until_complete()
        }
    assert finished == {"a": 6, "b": 6, "c": 6}

    # Case 2: 2 slots with async_pipeline=False and async_scheduling=True.
    cfg_np = CoopConfig(
        slots=(
            _make_slot(tiny_llama_dir, "a", async_scheduling=True),
            _make_slot(tiny_llama_dir, "b", async_scheduling=True),
        ),
        device_soft_limit_bytes=_soft_limit_bytes(4),
        safety_margin_bytes=256 << 20,
        async_pipeline=False,
        elastic_mode="shared_vmm",
    )
    with CoopOfflineRunner(cfg_np) as runner:
        runner.add_request("a", "r1", [2, 3, 4], sp)
        runner.add_request("b", "r1", [2, 3, 4], sp)
        finished_np = {
            o.model_id: len(o.output.outputs[0].token_ids)
            for o in runner.run_until_complete()
        }
    assert finished_np == {"a": 6, "b": 6}


def test_ipc_coop_engine_msgpack_cancel_stats_and_watchdog(tiny_llama_dir: Path):
    """P0-6 + P1-2 regression: Msgpack IPC, streaming, cancel, stats, watchdog."""
    cfg_path = tiny_llama_dir / "coop_ipc.json"
    cfg_path.write_text(
        json.dumps(
            {
                "device_soft_limit_bytes": _soft_limit_bytes(4),
                "safety_margin_bytes": 256 << 20,
                "async_pipeline": True,
                "elastic_mode": "shared_vmm",
                "spatial_mode": "concurrent",
                "max_concurrent_prefills": 1,
                "slots": [
                    {
                        "model_id": "a",
                        "model": str(tiny_llama_dir),
                        "cudagraph_decode_only": False,
                        "engine_args": {
                            "load_format": "dummy",
                            "dtype": "float16",
                            "max_model_len": 64,
                            "max_num_seqs": 2,
                        },
                    },
                    {
                        "model_id": "b",
                        "model": str(tiny_llama_dir),
                        "cudagraph_decode_only": False,
                        "engine_args": {
                            "load_format": "dummy",
                            "dtype": "float16",
                            "max_model_len": 64,
                            "max_num_seqs": 2,
                        },
                    },
                ],
            }
        )
    )

    async def _run() -> None:
        cfg = load_coop_config(cfg_path)
        async with IPCAsyncCoopEngine(cfg_path, cfg) as engine:
            sp = SamplingParams(
                temperature=0.0,
                max_tokens=6,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )

            async def collect(mid: str) -> list[int]:
                toks: list[int] = []
                async for out in engine.generate(mid, [2, 3, 4], sp):
                    toks.extend(out.outputs[0].token_ids)
                return toks

            ra, rb = await asyncio.gather(collect("a"), collect("b"))
            assert len(ra) == 6 and len(rb) == 6

            # Query endpoints work over typed Msgpack IPC.
            ledger = await engine.memory_ledger()
            elastic = await engine.elastic_stats()
            spatial = await engine.spatial_stats()
            assert ledger.cache_budget > 0
            assert elastic.active_backend == "vmm"
            assert spatial.enabled is True

            # Mid-stream cancellation does not hang or leak.
            long_sp = SamplingParams(
                temperature=0.0,
                max_tokens=40,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )
            seen = 0
            async for out in engine.generate("a", [2, 3, 4], long_sp):
                seen += len(out.outputs[0].token_ids)
                if seen >= 2:
                    break
            assert seen >= 2

            # Subprocess crash watchdog fails fast (< 5s) instead of hanging.
            assert engine._proc is not None and engine._proc.pid is not None
            os.kill(engine._proc.pid, signal.SIGKILL)
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(engine.spatial_stats(), timeout=5.0)

    asyncio.run(_run())


def test_rocm_hw_queue_configuration_and_contiguous_stream_binding(monkeypatch):
    """Verify ROCm HWQ modulo-4 collision mitigation."""
    from vllm.v1.coop.worker import configure_rocm_hw_queues

    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    configure_rocm_hw_queues(2)
    assert int(os.environ["GPU_MAX_HW_QUEUES"]) >= 10

    # Existing user override must be preserved.
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", "16")
    configure_rocm_hw_queues(2)
    assert os.environ["GPU_MAX_HW_QUEUES"] == "16"


def test_ipc_init_error_surfaces_instead_of_masked_exit(tiny_llama_dir: Path):
    """Issue 6 regression: child _InitErrorEvent must flush before exit."""
    bad_cfg = tiny_llama_dir / "does_not_exist.json"
    dummy_cfg = CoopConfig(
        slots=(_make_slot(tiny_llama_dir, "a"),),
        device_soft_limit_bytes=_soft_limit_bytes(4),
    )

    async def _run() -> None:
        engine = IPCAsyncCoopEngine(bad_cfg, dummy_cfg)
        with pytest.raises(RuntimeError, match="Coop IPC EngineCore init failed:"):
            await asyncio.wait_for(engine.start(), timeout=15.0)
        await engine.aclose()

    asyncio.run(_run())


def test_ready_orders_prunes_stale_notifications():
    """Issue 5 regression: late waiter notifications must not leak _ready_orders."""
    from queue import SimpleQueue
    from types import SimpleNamespace

    from vllm.v1.coop.engine_core import CoopEngineCore

    fake = SimpleNamespace(
        _ready_queue=SimpleQueue(),
        _ready_orders=set(),
        _slot_queues={"a": [SimpleNamespace(launch_order=42)]},
        _all_in_flight=lambda: [SimpleNamespace(launch_order=42)],
    )
    fake._ready_queue.put(("a", 41))  # stale order already harvested
    fake._ready_queue.put(("a", 42))  # active order
    CoopEngineCore._drain_ready_queue(fake)  # type: ignore[arg-type]
    assert fake._ready_orders == {42}


