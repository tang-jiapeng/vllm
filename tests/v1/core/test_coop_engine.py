# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from threading import Thread

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, TokenizersBackend

from vllm import LLM, SamplingParams
from vllm.config import get_current_vllm_config_or_none
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
from vllm.v1.coop import CoopConfig, CoopOfflineRunner, SlotSpec
from vllm.v1.coop.engine_core import CoopEngineCore
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.worker.gpu.sample.logit_bias import MAX_NUM_ALLOWED_TOKEN_IDS

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(
        not current_platform.is_cuda_alike(), reason="Coop requires CUDA or ROCm"
    ),
]


@pytest.fixture
def tiny_model_path(tmp_path, monkeypatch):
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


@pytest.fixture
def make_tiny_model_args(tiny_model_path):
    def make(
        *,
        chunked_prefill=True,
        max_num_scheduled_tokens=2,
        skip_tokenizer_init=True,
        load_format="dummy",
    ):
        return dict(
            model=str(tiny_model_path),
            load_format=load_format,
            dtype="float16",
            max_model_len=64,
            max_num_seqs=2,
            max_num_batched_tokens=64,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            enable_chunked_prefill=chunked_prefill,
            enable_prefix_caching=False,
            enable_extensible_kv_cache=False,
            skip_tokenizer_init=skip_tokenizer_init,
            enforce_eager=True,
            async_scheduling=False,
        )

    return make


@pytest.fixture
def make_coop_config(make_tiny_model_args):
    def make(**kwargs):
        slots = tuple(
            SlotSpec(
                model_id,
                EngineArgs(**make_tiny_model_args(**kwargs)).create_engine_config(),
                max_queued_reqs=1,
                static_cache_fraction=0.05,
            )
            for model_id in ("a", "b")
        )
        return CoopConfig(
            slots, device_soft_limit_bytes=2 << 30, safety_margin_bytes=128 << 20
        )

    return make


@pytest.fixture
def make_engine(make_coop_config):
    @contextmanager
    def make(**kwargs):
        engine = CoopEngineCore(make_coop_config(**kwargs))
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


@pytest.fixture
def offline_runner(make_coop_config):
    with CoopOfflineRunner(make_coop_config(skip_tokenizer_init=False)) as runner:
        yield runner


def greedy(**kwargs):
    return SamplingParams(
        temperature=0, ignore_eos=True, allowed_token_ids=[4], **kwargs
    )


def test_coop_offline_text_and_token_prompts_match_and_keep_their_slot(offline_runner):
    runner = offline_runner
    runner.add_request("a", "same", "hello world", greedy(max_tokens=2, logprobs=1))
    runner.add_request(
        "b", "same", TokensPrompt(prompt_token_ids=[2, 3]), greedy(max_tokens=2)
    )

    (first,) = runner.step()
    first_tokens = list(first.output.outputs[0].token_ids)
    results = {entry.model_id: entry for entry in runner.run_until_complete()}

    assert first_tokens == list(first.output.outputs[0].token_ids) == [4]
    assert set(results) == {"a", "b"}
    for entry in results.values():
        assert entry.request_id == entry.output.request_id == "same"
        assert entry.output.prompt_token_ids == [2, 3]
        (completion,) = entry.output.outputs
        assert list(completion.token_ids) == [4, 4]
        assert completion.text.strip() == "answer answer"
        assert completion.finish_reason == "length"
    assert len(results["a"].output.outputs[0].logprobs) == 2


def test_coop_offline_stop_string_releases_scheduler_for_id_reuse(offline_runner):
    runner = offline_runner
    handle = runner.add_request(
        "a", "same", "hello world", greedy(max_tokens=3, stop="answer")
    )

    (stop,) = runner.step()

    assert stop.handle == handle
    (completion,) = stop.output.outputs
    assert completion.finish_reason == "stop"
    assert completion.stop_reason == "answer"
    assert "answer" not in completion.text
    replacement = runner.add_request("a", "same", [2, 3], greedy(max_tokens=1))
    assert not runner.cancel(handle)
    (after,) = runner.run_until_complete()
    assert after.handle == replacement
    assert after.output.outputs[0].finish_reason == "length"


def test_coop_offline_delta_drains_only_undelivered_chunks(offline_runner):
    runner = offline_runner
    runner.add_request(
        "a",
        "stream",
        [2, 3],
        greedy(max_tokens=3, logprobs=1, output_kind=RequestOutputKind.DELTA),
    )

    (delivered,) = runner.step()
    (remaining,) = runner.run_until_complete()

    assert list(delivered.output.outputs[0].token_ids) == [4]
    assert list(remaining.output.outputs[0].token_ids) == [4, 4]
    assert len(remaining.output.outputs[0].logprobs) == 2
    assert remaining.output.finished


def test_coop_offline_checks_capacity_before_render_and_drains_cancel(offline_runner):
    runner = offline_runner
    handle = runner.add_request(
        "a",
        "same",
        "hello world",
        greedy(max_tokens=3, output_kind=RequestOutputKind.DELTA),
    )
    with pytest.raises(ValueError, match="max_queued_reqs"):
        runner.add_request("a", "overflow", [64], greedy(max_tokens=1))
    (delivered,) = runner.step()
    with pytest.raises(ValueError, match="max_queued_reqs"):
        runner.add_request("a", "overflow", "hello world", greedy(max_tokens=1))
    assert runner.cancel(handle)

    (aborted,) = runner.run_until_complete()

    assert aborted.handle == handle
    assert aborted.cancelled
    assert not aborted.output.outputs[0].token_ids
    assert list(delivered.output.outputs[0].token_ids) == [4]
    replacement = runner.add_request("a", "same", [2, 3], greedy(max_tokens=1))
    (after,) = runner.run_until_complete()
    assert after.handle == replacement
    assert not after.cancelled


def test_coop_offline_rejects_invalid_text_inputs_before_admission(offline_runner):
    runner = offline_runner
    params = greedy(max_tokens=1)
    with pytest.raises(KeyError, match="unknown"):
        runner.add_request("unknown", "same", "hello world", params)
    with pytest.raises(VLLMValidationError, match="out of vocabulary"):
        runner.add_request("a", "same", [64], params)
    with pytest.raises(VLLMValidationError, match="maximum model length"):
        runner.add_request("a", "same", [2] * 64, params)
    with pytest.raises(ValueError, match="explicit seed"):
        runner.add_request("a", "same", [2], SamplingParams(temperature=0.7))
    with pytest.raises(ValueError, match="structured outputs"):
        runner.add_request(
            "a",
            "same",
            [2],
            greedy(structured_outputs=StructuredOutputsParams(choice=["answer"])),
        )
    handle = runner.add_request("a", "same", [2, 3], params)
    (valid,) = runner.run_until_complete()
    assert valid.handle == handle
    assert valid.output.finished


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.FINAL_ONLY, RequestOutputKind.DELTA]
)
def test_coop_offline_cancel_discards_undelivered_output(offline_runner, output_kind):
    runner = offline_runner
    handle = runner.add_request(
        "a",
        "cancel",
        "hello world",
        greedy(
            max_tokens=3,
            logprobs=1,
            output_kind=output_kind,
            stop="never matched by the generated answer",
        ),
    )
    delivered = runner.step()
    assert runner.cancel(handle)

    (result,) = runner.run_until_complete()
    (completion,) = result.output.outputs

    assert result.cancelled
    assert completion.text == ""
    assert list(completion.token_ids) == []
    assert completion.logprobs is None
    if output_kind == RequestOutputKind.DELTA:
        (first,) = delivered
        assert list(first.output.outputs[0].token_ids) == [4]
    else:
        assert delivered == []


def test_coop_offline_checks_sampler_buffers_before_admission(offline_runner):
    runner = offline_runner
    params = [
        ("seed", SamplingParams(temperature=0.7, seed=1 << 63)),
        ("min_tokens", greedy(max_tokens=1 << 31, min_tokens=1 << 31)),
        (
            "allowed_token_ids",
            SamplingParams(
                temperature=0,
                allowed_token_ids=[4] * (MAX_NUM_ALLOWED_TOKEN_IDS + 1),
            ),
        ),
    ]
    for parameter, sampling_params in params:
        with pytest.raises(VLLMValidationError, match=parameter):
            runner.add_request("a", "same", [2, 3], sampling_params)

    valid = runner.add_request("a", "same", [2, 3], greedy(max_tokens=1))
    peer = runner.add_request("b", "same", [2, 3], greedy(max_tokens=1))
    assert {result.handle for result in runner.run_until_complete()} == {valid, peer}


def test_coop_offline_interleaved_slots_match_native_llm(
    tiny_model_path, make_tiny_model_args, make_coop_config
):
    from transformers import LlamaForCausalLM

    config = LlamaConfig.from_pretrained(tiny_model_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        LlamaForCausalLM(config).save_pretrained(tiny_model_path)

    prompt = TokensPrompt(prompt_token_ids=[2, 3, 4, 3, 2])
    params = {
        "a": SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
        "b": SamplingParams(
            temperature=0.7, top_k=16, seed=47, max_tokens=3, ignore_eos=True
        ),
    }

    args = dict(load_format="auto", skip_tokenizer_init=False)
    llm = LLM(**make_tiny_model_args(**args), kv_cache_memory_bytes=16 << 20)
    try:
        expected = {
            name: llm.generate([prompt], sampling, use_tqdm=False)[0].outputs[0]
            for name, sampling in params.items()
        }
    finally:
        llm.llm_engine.engine_core.shutdown()
        llm.llm_engine.renderer.shutdown()

    with CoopOfflineRunner(make_coop_config(**args)) as runner:
        for name, sampling in params.items():
            runner.add_request(name, "same", prompt, sampling)
        results = runner.run_until_complete()

    assert len(results) == len(expected)
    assert {item.model_id for item in results} == expected.keys()
    for item in results:
        assert item.request_id == item.output.request_id == "same"
        assert item.output.finished
        (output,) = item.output.outputs
        baseline = expected[item.model_id]
        assert output.token_ids == baseline.token_ids
        assert output.text == baseline.text
        assert output.finish_reason == baseline.finish_reason == "length"


def test_coop_engine_rejects_unseeded_random_and_runs_worker_step_standalone(
    make_engine,
):
    with make_engine() as engine:
        unseeded = EngineCoreRequest(
            request_id="rand",
            prompt_token_ids=[1, 1],
            mm_features=None,
            sampling_params=SamplingParams(temperature=0.7, max_tokens=1),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        with pytest.raises(ValueError, match="explicit seed"):
            engine.add_request("a", unseeded)

        engine.add_request("a", make_request("direct", max_tokens=1))
        scheduled = engine.slots["a"].scheduler.schedule()
        previous_config = get_current_vllm_config_or_none()
        output = engine._worker.run_slot_step("a", scheduled)
        assert get_current_vllm_config_or_none() is previous_config
        assert len(output.sampled_token_ids) == 1


def test_coop_engine_enforces_owner_thread_and_recovers_after_failed_init(
    make_coop_config,
):
    bad_config = CoopConfig(
        make_coop_config().slots,
        device_soft_limit_bytes=128 << 20,
        safety_margin_bytes=127 << 20,
    )
    with pytest.raises(ValueError, match="no KV cache budget"):
        CoopEngineCore(bad_config)

    with CoopOfflineRunner(make_coop_config(skip_tokenizer_init=False)) as runner:
        errors: list[Exception] = []

        def call_from_other_thread() -> None:
            for op in (
                runner.step,
                lambda: runner.add_request("a", "x", [2, 3], greedy(max_tokens=1)),
                runner.close,
            ):
                try:
                    op()
                except Exception as exc:
                    errors.append(exc)

        thread = Thread(target=call_from_other_thread)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert len(errors) == 3
        assert all(
            isinstance(err, RuntimeError) and "owner thread" in str(err)
            for err in errors
        )

        handle = runner.add_request("a", "ok", [2, 3], greedy(max_tokens=1))
        (result,) = runner.run_until_complete()
        assert result.handle == handle
        assert result.output.finished


@pytest.mark.cpu_test
def test_coop_out_of_order_completion_drr_and_peer_chunking():
    from types import SimpleNamespace

    from vllm.v1.coop.engine_core import _PendingSlotStep
    from vllm.v1.coop.telemetry import SpatialStats
    from vllm.v1.outputs import AsyncModelRunnerOutput

    class _FakeEvent:
        def __init__(self, ready: bool) -> None:
            self.ready = ready
            self.synced = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.synced += 1
            self.ready = True

    class _FakeAsyncOut(AsyncModelRunnerOutput):
        def __init__(self, ready: bool) -> None:
            self.copy_event = _FakeEvent(ready)

        def get_output(self):
            return SimpleNamespace()

        def get_kv_connector_output(self):
            return None

    class _FakeSched:
        def __init__(self, *, decoding: bool, budget: int = 512) -> None:
            self.scheduler_config = SimpleNamespace(enable_chunked_prefill=True)
            self.max_num_scheduled_tokens = budget
            self.waiting = [] if decoding else [SimpleNamespace()]
            self.running = (
                [SimpleNamespace(num_computed_tokens=10, num_prompt_tokens=8)]
                if decoding
                else []
            )
            self.seen_budgets: list[int] = []
            self.zero_on_clamp = False

        def has_requests(self) -> bool:
            return True

        def schedule(self):
            self.seen_budgets.append(self.max_num_scheduled_tokens)
            tokens = (
                0
                if self.zero_on_clamp and self.max_num_scheduled_tokens < 512
                else self.max_num_scheduled_tokens
            )
            return SimpleNamespace(total_num_scheduled_tokens=tokens)

    engine = CoopEngineCore.__new__(CoopEngineCore)
    slow_sched = _FakeSched(decoding=False)
    fast_sched = _FakeSched(decoding=True)
    slow_slot = SimpleNamespace(
        spec=SimpleNamespace(model_id="slow", gpu_time_weight=1.0),
        scheduler=slow_sched,
    )
    fast_slot = SimpleNamespace(
        spec=SimpleNamespace(model_id="fast", gpu_time_weight=1.0),
        scheduler=fast_sched,
    )
    engine.slots = {"slow": slow_slot, "fast": fast_slot}  # type: ignore[dict-item]
    engine._slot_order = ("slow", "fast")
    engine._next_slot_index = 0
    engine._scheduling_policy = "gpu_time_drr"
    engine._peer_aware_chunk_tokens = 64
    engine._in_flight = {}
    engine._in_flight_models = set()
    engine._out_of_order_completions = 0
    engine._ewma_decode_ms = {"slow": 50.0, "fast": 10.0}
    engine._ewma_prefill_ms = {"slow": 500.0, "fast": 100.0}
    engine._deficit_ms = {"slow": 0.0, "fast": 0.0}
    engine._worker = SimpleNamespace(
        spatial_stats=SpatialStats(configured_mode="complementary", enabled=True)
    )

    # 1. Out-of-order ready-first pop avoids synchronizing the unready slow slot.
    slow_out = _FakeAsyncOut(ready=False)
    fast_out = _FakeAsyncOut(ready=True)
    dummy_sched_out = SimpleNamespace(total_num_scheduled_tokens=1)
    engine._in_flight["slow"] = _PendingSlotStep(
        "slow", slow_slot, dummy_sched_out, slow_out, 0, launch_order=0, expected_ms=500
    )  # type: ignore[arg-type]
    engine._in_flight["fast"] = _PendingSlotStep(
        "fast", fast_slot, dummy_sched_out, fast_out, 0, launch_order=1, expected_ms=10
    )  # type: ignore[arg-type]
    engine._in_flight_models = {"slow", "fast"}
    popped = engine._pop_ready_or_wait()
    assert popped.model_id == "fast"
    assert slow_out.copy_event.synced == 0
    assert engine._out_of_order_completions == 1

    # 2. GPU-time DRR dispatches fast (10 ms) more often than slow (50 ms).
    engine._in_flight.clear()
    engine._in_flight_models.clear()
    counts = {"slow": 0, "fast": 0}
    for _ in range(12):
        picked = engine._pick_next_slot()
        assert picked is not None
        mid = picked.spec.model_id
        counts[mid] += 1
        engine._deficit_ms[mid] -= engine._ewma_decode_ms[mid]
    assert counts["fast"] >= 8 and counts["slow"] >= 1

    # 3. peer_aware_chunk_tokens clamps prefill while peer decodes and restores.
    out_clamped = engine._schedule_slot("slow", slow_sched)  # type: ignore[arg-type]
    assert out_clamped.total_num_scheduled_tokens == 64
    assert slow_sched.max_num_scheduled_tokens == 512

    # Atomic fallback to full budget if clamped schedule returns 0 tokens.
    slow_sched.zero_on_clamp = True
    out_fallback = engine._schedule_slot("slow", slow_sched)  # type: ignore[arg-type]
    assert out_fallback.total_num_scheduled_tokens == 512
    assert slow_sched.max_num_scheduled_tokens == 512
