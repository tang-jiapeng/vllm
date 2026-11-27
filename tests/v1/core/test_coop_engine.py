# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager

import pytest
from transformers import LlamaConfig

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.engine_core import CoopEngineCore
from vllm.v1.engine import EngineCoreRequest, FinishReason

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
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

    @contextmanager
    def make(*, chunked_prefill=True, max_num_scheduled_tokens=2):
        args = EngineArgs(
            model=str(tmp_path),
            load_format="dummy",
            dtype="float16",
            max_model_len=64,
            max_num_seqs=2,
            max_num_batched_tokens=64,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            enable_chunked_prefill=chunked_prefill,
            enable_prefix_caching=False,
            enable_extensible_kv_cache=False,
            skip_tokenizer_init=True,
            enforce_eager=True,
            async_scheduling=False,
        )
        slots = tuple(
            SlotSpec(
                model_id,
                args.create_engine_config(),
                max_queued_reqs=1,
                static_cache_fraction=0.05,
            )
            for model_id in ("a", "b")
        )
        engine = CoopEngineCore(
            CoopConfig(
                slots, device_soft_limit_bytes=2 << 30, safety_margin_bytes=128 << 20
            )
        )
        try:
            yield engine
        finally:
            engine.close()

    return make


def make_request(request_id, *, prompt_len=2, max_tokens=2):
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1] * prompt_len,
        mm_features=None,
        sampling_params=SamplingParams(
            temperature=0, max_tokens=max_tokens, ignore_eos=True
        ),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def test_coop_rejects_unschedulable_prefill_without_chunking(make_engine):
    with make_engine(chunked_prefill=False) as engine:
        with pytest.raises(ValueError, match="max_num_scheduled_tokens"):
            engine.add_request("a", make_request("same", prompt_len=3))

        first = engine.add_request("a", make_request("same"))
        peer = engine.add_request("b", make_request("same"))
        results = list(engine.run_until_complete())

    assert {
        entry.handle
        for step in results
        for entry in step.outputs
        if entry.output.finish_reason == FinishReason.LENGTH
    } == {first, peer}


def test_coop_round_robin_handles_chunked_prefill_and_cleanup(make_engine):
    with make_engine(max_num_scheduled_tokens=1) as engine:
        first = engine.add_request("b", make_request("same", max_tokens=1))
        first_step = engine.step()
        assert first_step.model_id == "b"
        assert first_step.num_scheduled_tokens == 1
        assert not first_step.outputs
        second = engine.add_request("a", make_request("same", max_tokens=1))
        results = list(engine.run_until_complete())
        assert engine.step().model_id is None

    assert [step.model_id for step in results if step.num_scheduled_tokens] == [
        "a",
        "b",
        "a",
    ]
    assert [step.model_id for step in results if step.num_cleaned_requests] == [
        "b",
        "a",
    ]
    assert [
        entry.handle
        for step in results
        for entry in step.outputs
        if entry.output.finish_reason == FinishReason.LENGTH
    ] == [first, second]


def test_coop_waiting_cancel_releases_capacity_for_same_external_id(make_engine):
    with make_engine() as engine:
        old = engine.add_request("a", make_request("same"))
        peer = engine.add_request("b", make_request("same", max_tokens=1))
        with pytest.raises(ValueError, match="max_queued_reqs"):
            engine.add_request("a", make_request("overflow"))
        assert engine.cancel(old)
        assert engine.cancel(old)

        cancelled = engine.step()
        assert cancelled.num_scheduled_tokens == 0
        assert cancelled.num_cleaned_requests == 1
        (entry,) = cancelled.outputs
        assert entry.handle == old
        assert entry.output.finish_reason == FinishReason.ABORT

        replacement = engine.add_request("a", make_request("same", max_tokens=1))
        assert not engine.cancel(old)
        results = list(engine.run_until_complete())
        assert engine.step().model_id is None

    assert {
        entry.handle
        for step in results
        for entry in step.outputs
        if entry.output.finish_reason == FinishReason.LENGTH
    } == {replacement, peer}
