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


def test_coop_all_graph_slots_match_eager_outputs(tiny_graph_model):
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    prompts = {"a": [2, 3, 4], "b": [4, 3, 2, 5]}

    def run(graph: bool) -> dict[str, list[int]]:
        config = CoopConfig(
            slots=tuple(
                SlotSpec(
                    model_id,
                    _make_slot_config(tiny_graph_model, graph=graph),
                    max_queued_reqs=2,
                    static_cache_fraction=0.05,
                )
                for model_id in ("a", "b")
            ),
            device_soft_limit_bytes=2 << 30,
            safety_margin_bytes=128 << 20,
        )
        with CoopOfflineRunner(config) as runner:
            for model_id, prompt in prompts.items():
                runner.add_request(model_id, "r1", prompt, params)
            outputs = runner.run_until_complete()
        return {
            item.model_id: list(item.output.outputs[0].token_ids) for item in outputs
        }

    assert run(graph=True) == run(graph=False)
