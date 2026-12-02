# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import LlamaConfig

from tests.v1.core.utils import new_kv_cache_layer, new_mamba_layer
from vllm.config import (
    CacheConfig,
    CompilationMode,
    CUDAGraphMode,
    DeviceConfig,
    MambaConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.model_executor.layers.mamba.ops import ssu_dispatch
from vllm.platforms import current_platform
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.kv_cache import (
    get_slot_cache_budgets,
    plan_slot_kv_cache,
    validate_shared_mamba_ssu,
)
from vllm.v1.coop.slot import RequestRegistry
from vllm.v1.coop.worker import CoopMultiModelWorker, use_slot_context
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.workspace import (
    WorkspaceManager,
    current_workspace_manager,
    init_workspace_manager,
    reset_workspace_manager,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture
def make_config(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)

    def make(
        dtype="float16", *, cache_config=None, gpu_ids=None, scheduler_config=None
    ):
        native = VllmConfig(
            model_config=ModelConfig(
                model=str(tmp_path),
                dtype=dtype,
                max_model_len=64,
                skip_tokenizer_init=True,
                enforce_eager=True,
            ),
            parallel_config=ParallelConfig(assigned_physical_gpu_ids=gpu_ids),
            cache_config=cache_config
            or CacheConfig(
                enable_prefix_caching=False, enable_extensible_kv_cache=False
            ),
            scheduler_config=scheduler_config
            or SchedulerConfig.default_factory(
                max_model_len=64, async_scheduling=False
            ),
        )
        # Construct on the host platform, then validate the intended GPU config.
        native.device_config = DeviceConfig(device="cuda")
        return native

    return make


def test_coop_rejects_a_scheduled_token_limit_above_runner_capacity(make_config):
    scheduler = SchedulerConfig.default_factory(
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_num_scheduled_tokens=65,
        async_scheduling=False,
    )
    native = make_config(scheduler_config=scheduler)

    with pytest.raises(
        ValueError,
        match="max_num_scheduled_tokens must not exceed max_num_batched_tokens",
    ):
        CoopConfig((SlotSpec("a", native),), 8 << 30)


def test_coop_accepts_heterogeneous_slots_with_a_shared_budget(make_config):
    first = make_config("bfloat16")
    second = make_config("float16")

    config = CoopConfig(
        slots=(SlotSpec("a", first, static_cache_fraction=0.25), SlotSpec("b", second)),
        device_soft_limit_bytes=8 << 30,
    )

    assert config.slots[0].vllm_config is first
    assert config.slots[1].vllm_config is second
    assert first.model_config.dtype == torch.bfloat16
    assert second.model_config.dtype == torch.float16


def test_coop_accepts_different_all_reduce_options_on_one_rank(make_config):
    first = make_config()
    second = make_config()
    first.parallel_config.disable_custom_all_reduce = True
    second.parallel_config.disable_custom_all_reduce = False

    slots = (SlotSpec("a", first), SlotSpec("b", second))
    assert CoopConfig(slots, 8 << 30).slots == slots


def test_coop_rejects_duplicate_model_ids(make_config):
    slots = (SlotSpec("a", make_config()), SlotSpec("a", make_config()))

    with pytest.raises(ValueError, match="Duplicate model_id"):
        CoopConfig(slots, 8 << 30)


def test_coop_rejects_shared_cache_config(make_config):
    first = make_config()
    second = make_config(cache_config=first.cache_config)

    with pytest.raises(ValueError, match="shares mutable configuration"):
        CoopConfig((SlotSpec("a", first), SlotSpec("b", second)), 8 << 30)


def test_coop_rejects_different_gpu_selections(make_config):
    first = make_config(gpu_ids=[0])
    second = make_config(gpu_ids=[1])

    with pytest.raises(ValueError, match="same GPU selection"):
        CoopConfig((SlotSpec("a", first), SlotSpec("b", second)), 8 << 30)


@pytest.mark.parametrize(
    ("section", "setting", "value", "error"),
    [
        (
            "compilation_config",
            "mode",
            CompilationMode.STOCK_TORCH_COMPILE,
            "CompilationMode.NONE or VLLM_COMPILE",
        ),
        (
            "compilation_config",
            "cudagraph_mode",
            CUDAGraphMode.FULL_DECODE_ONLY,
            "enforce_eager requires CUDAGraphMode.NONE",
        ),
        ("model_config", "original_max_model_len", -1, "fixed positive max_model_len"),
        (
            "scheduler_config",
            "prefill_schedule_interval",
            2,
            "native scheduler and prefill interval 1",
        ),
        ("cache_config", "enable_extensible_kv_cache", True, "VMM KV caches"),
        (
            "cache_config",
            "kv_cache_memory_bytes",
            512 << 20,
            "per-slot cache overrides",
        ),
        ("parallel_config", "data_parallel_size", 2, "single GPU rank"),
    ],
)
def test_coop_rejects_incompatible_native_settings(
    make_config, section, setting, value, error
):
    native = make_config()
    setattr(getattr(native, section), setting, value)

    with pytest.raises(ValueError, match=error):
        CoopConfig((SlotSpec("a", native),), 8 << 30)


def test_coop_accepts_per_slot_decode_graph_and_async_pipeline(make_config):
    graph_cfg = make_config()
    graph_cfg.model_config.enforce_eager = False
    graph_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY

    eager_cfg = make_config()

    config = CoopConfig(
        (SlotSpec("a", graph_cfg), SlotSpec("b", eager_cfg)),
        device_soft_limit_bytes=8 << 30,
        async_pipeline=True,
    )
    assert config.async_pipeline is True

    bad_cfg = make_config()
    bad_cfg.model_config.enforce_eager = False
    bad_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    with pytest.raises(ValueError, match="VLLM_COMPILE"):
        CoopConfig((SlotSpec("a", bad_cfg),), 8 << 30)

    compile_cfg = make_config()
    compile_cfg.model_config.enforce_eager = False
    compile_cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
    compile_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    ok_compile = CoopConfig(
        (SlotSpec("a", compile_cfg), SlotSpec("b", eager_cfg)),
        device_soft_limit_bytes=8 << 30,
        async_pipeline=True,
        graph_pool_mode="per_slot",
    )
    assert ok_compile.graph_pool_mode == "per_slot"

    with pytest.raises(ValueError, match="shared_vmm"):
        CoopConfig(
            (SlotSpec("a", eager_cfg),),
            device_soft_limit_bytes=8 << 30,
            elastic_mode="shared_vmm",
            elastic_backend="rebuild",
        )

    with pytest.raises(ValueError, match="async_pipeline"):
        CoopConfig(
            (SlotSpec("a", eager_cfg),),
            device_soft_limit_bytes=8 << 30,
            spatial_mode="auto",
        )


@pytest.mark.cpu_test
def test_coop_validates_rfc2_execution_and_multimodal_options(make_config):
    from vllm.config import MultiModalConfig

    mm_cfg = make_config()
    mm_cfg.model_config.multimodal_config = MultiModalConfig(
        language_model_only=False, enable_mm_embeds=False
    )
    mm_cfg.compilation_config.cudagraph_mm_encoder = True

    with pytest.raises(ValueError, match="cudagraph_mm_encoder"):
        CoopConfig(
            (SlotSpec("a", mm_cfg),),
            device_soft_limit_bytes=8 << 30,
            graph_pool_mode="shared",
        )

    ok = CoopConfig(
        (
            SlotSpec(
                "a",
                mm_cfg,
                gpu_time_weight=2.0,
                stream_priority=-1,
            ),
        ),
        device_soft_limit_bytes=8 << 30,
        scheduling_policy="gpu_time_drr",
        graph_pool_mode="per_slot",
        peer_aware_chunk_tokens=128,
    )
    assert ok.scheduling_policy == "gpu_time_drr"
    assert ok.graph_pool_mode == "per_slot"
    assert ok.peer_aware_chunk_tokens == 128

    embeds_cfg = make_config()
    embeds_cfg.model_config.multimodal_config = MultiModalConfig(
        language_model_only=False, enable_mm_embeds=True
    )
    with pytest.raises(ValueError, match="precomputed multimodal embeddings"):
        CoopConfig((SlotSpec("a", embeds_cfg),), 8 << 30)

    graph_a, graph_b = make_config(), make_config()
    for cfg in (graph_a, graph_b):
        cfg.model_config.enforce_eager = False
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    with pytest.raises(ValueError, match="graph_pool_mode='per_slot'"):
        CoopConfig(
            (SlotSpec("a", graph_a), SlotSpec("b", graph_b)),
            device_soft_limit_bytes=8 << 30,
            async_pipeline=True,
            spatial_mode="concurrent",
            graph_pool_mode="shared",
        )


@pytest.mark.cpu_test
def test_coop_validates_pr2_prefix_compaction_and_weight_elasticity(make_config):
    cfg_a, cfg_b = make_config(), make_config()
    cfg_a.cache_config.enable_prefix_caching = True
    cfg_b.cache_config.enable_prefix_caching = True

    ok = CoopConfig(
        (
            SlotSpec("a", cfg_a, min_kv_fraction=0.3),
            SlotSpec("b", cfg_b, min_kv_fraction=0.3),
        ),
        device_soft_limit_bytes=8 << 30,
        elastic_mode="shared_vmm",
        vmm_rebalance_cooldown_ms=50.0,
        vmm_tail_compaction=True,
        weight_elasticity="sleep_cpu",
        offload_weights_after_ms=100.0,
    )
    assert ok.vmm_tail_compaction is True
    assert ok.weight_elasticity == "sleep_cpu"

    with pytest.raises(ValueError, match="min_kv_fraction"):
        CoopConfig(
            (
                SlotSpec("a", cfg_a, min_kv_fraction=0.6),
                SlotSpec("b", cfg_b, min_kv_fraction=0.5),
            ),
            device_soft_limit_bytes=8 << 30,
        )

    with pytest.raises(ValueError, match="weight_elasticity"):
        CoopConfig(
            (SlotSpec("a", cfg_a),),
            device_soft_limit_bytes=8 << 30,
            elastic_mode="static",
            weight_elasticity="sleep_cpu",
        )

    cfg_b.cache_config.prefix_caching_hash_algo = "xxhash"
    cfg_a.cache_config.prefix_caching_hash_algo = "sha256"
    with pytest.raises(ValueError, match="prefix_caching_hash_algo"):
        CoopConfig((SlotSpec("a", cfg_a), SlotSpec("b", cfg_b)), 8 << 30)


@pytest.mark.parametrize(
    ("second_fraction", "error"), [(None, "remains"), (0.5, "sum")]
)
def test_coop_rejects_cache_fractions_that_exhaust_the_budget(
    make_config, second_fraction, error
):
    slots = (
        SlotSpec("a", make_config(), static_cache_fraction=1),
        SlotSpec("b", make_config(), static_cache_fraction=second_fraction),
    )

    with pytest.raises(ValueError, match=error):
        CoopConfig(slots, 8 << 30)


def test_coop_requires_memory_headroom(make_config):
    with pytest.raises(ValueError, match="safety_margin_bytes"):
        CoopConfig((SlotSpec("a", make_config()),), 2 << 30)


@pytest.mark.parametrize(
    ("fractions", "expected"),
    [
        ((0.5, None, None), {"a": 42, "b": 21, "c": 21}),
        ((0.25, 0.25, 0.25), {"a": 21, "b": 21, "c": 21}),
    ],
)
def test_coop_divides_cache_budget_after_shared_headroom(
    make_config, fractions, expected
):
    slots = tuple(
        SlotSpec(model_id, make_config(), static_cache_fraction=fraction)
        for model_id, fraction in zip("abc", fractions)
    )
    config = CoopConfig(slots, device_soft_limit_bytes=120, safety_margin_bytes=4)

    assert (
        get_slot_cache_budgets(
            config, free_bytes=92, total_bytes=100, transient_peak_bytes=3
        )
        == expected
    )


@pytest.mark.parametrize(
    ("free_bytes", "error"),
    [
        (54, r"no KV cache budget \(-1 bytes\)"),
        (55, r"no KV cache budget \(0 bytes\)"),
        (56, "slot 'a' received a KV cache budget of 0 bytes"),
    ],
)
def test_coop_rejects_exhausted_cache_budget(make_config, free_bytes, error):
    config = CoopConfig(
        (SlotSpec("a", make_config(), static_cache_fraction=0.5),),
        device_soft_limit_bytes=50,
        safety_margin_bytes=4,
    )

    with pytest.raises(ValueError, match=error):
        get_slot_cache_budgets(
            config, free_bytes=free_bytes, total_bytes=100, transient_peak_bytes=1
        )


def test_coop_uses_native_capacity_for_mixed_cache_groups(make_config):
    cfg = make_config()
    cfg.cache_config.kv_cache_layout = "LBNHC"
    spec = SlotSpec("mixed", cfg)
    layers = {
        "full": new_kv_cache_layer(block_size=16),
        "window": new_kv_cache_layer(block_size=16, sliding_window=32),
    }
    groups = get_global_kv_cache_groups(cfg, [layers])
    assert len(groups) == 2
    budget = 1 << 20
    (expected,) = get_kv_cache_configs(cfg, [layers], [budget], groups)

    with pytest.raises(ValueError, match=r"slot 'mixed'.*1-byte budget"):
        plan_slot_kv_cache(spec, layers, groups, 1)
    worker_cache, scheduler_cache = plan_slot_kv_cache(spec, layers, groups, budget)

    assert worker_cache is not scheduler_cache
    assert scheduler_cache.num_blocks == worker_cache.num_blocks == expected.num_blocks
    assert scheduler_cache.kv_cache_groups == expected.kv_cache_groups
    assert scheduler_cache.kv_cache_layout == worker_cache.kv_cache_layout == "LBNHC"
    assert scheduler_cache.hash_block_size == worker_cache.hash_block_size == 16
    assert scheduler_cache.pipeline_stages == worker_cache.pipeline_stages
    assert (
        cfg.cache_config.kv_cache_size_tokens == get_kv_cache_capacity(cfg, expected)[0]
    )


def test_coop_requires_matching_ssu_settings_only_for_mamba2_slots(make_config):
    first = SlotSpec("first", make_config())
    second = SlotSpec("second", make_config())
    first.vllm_config.mamba_config = MambaConfig(backend="flashinfer")
    second.vllm_config.mamba_config = MambaConfig(
        backend="flashinfer", ssu_algorithm="horizontal"
    )
    mamba_layer = new_mamba_layer()

    validate_shared_mamba_ssu(
        [(first, [mamba_layer]), (second, [new_kv_cache_layer()])]
    )
    with pytest.raises(ValueError, match="first.*second.*Mamba2 SSU settings"):
        validate_shared_mamba_ssu([(first, [mamba_layer]), (second, [mamba_layer])])


def test_mamba_ssu_reinitializes_when_settings_change_in_the_same_process(
    make_config, monkeypatch
):
    cfg = make_config()
    layers = {"mamba": new_mamba_layer()}
    groups = get_global_kv_cache_groups(cfg, [layers])
    cache = KVCacheConfig(num_blocks=2, kv_cache_groups=groups, kv_cache_tensors=[])
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(ssu_dispatch, "_mamba_ssu_backend", None)
    monkeypatch.setattr(ssu_dispatch, "_flashinfer_replayssm_kernel", None)

    ssu_dispatch.initialize_mamba_ssu_backend(MambaConfig(), cache)
    ssu_dispatch.initialize_mamba_ssu_backend(
        MambaConfig(stochastic_rounding_philox_rounds=16), cache
    )

    assert ssu_dispatch.get_mamba_ssu_backend()._mamba_config == MambaConfig(
        stochastic_rounding_philox_rounds=16
    )


def test_request_ids_are_isolated_across_slots_and_reuse():
    requests = RequestRegistry()
    first = requests.register("a", 0, "same")
    sibling = requests.register("b", 0, "same")
    assert requests.get(first.internal_request_id) == first
    assert requests.get(sibling.internal_request_id) == sibling

    with pytest.raises(ValueError, match="already active"):
        requests.register("a", 0, "same")

    assert requests.remove(first.internal_request_id) == first
    replacement = requests.register("a", 0, "same")
    assert replacement.internal_request_id != first.internal_request_id
    assert requests.remove(first.internal_request_id) is None
    assert requests.get(replacement.internal_request_id) == replacement
    assert requests.get(sibling.internal_request_id) == sibling


def test_slot_context_restores_configuration_and_lane_after_exception(make_config):
    first = SlotSpec("a", make_config())
    second = SlotSpec("b", make_config())
    workspace = WorkspaceManager(torch.device("cpu"), num_ubatches=1, num_lanes=2)
    previous = get_current_vllm_config_or_none()

    with use_slot_context(first, 0):
        first_buffer = workspace.get_persistent("scratch", (4,), torch.int32)
        with (
            pytest.raises(ValueError, match="slot failure"),
            use_slot_context(second, 1),
        ):
            assert get_current_vllm_config() is second.vllm_config
            second_buffer = workspace.get_persistent("scratch", (4,), torch.int32)
            assert second_buffer.data_ptr() != first_buffer.data_ptr()
            raise ValueError("slot failure")

        assert get_current_vllm_config() is first.vllm_config
        assert workspace.get_persistent("scratch", (4,), torch.int32) is first_buffer
    assert get_current_vllm_config_or_none() is previous


def test_coop_worker_preserves_an_existing_workspace(make_config, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "0")
    config = CoopConfig((SlotSpec("a", make_config()),), 8 << 30)
    init_workspace_manager(torch.device("cpu"))
    workspace = current_workspace_manager()
    try:
        with pytest.raises(RuntimeError, match="uninitialized process runtime"):
            CoopMultiModelWorker(config)
        assert current_workspace_manager() is workspace
    finally:
        reset_workspace_manager()


def test_slot_completion_waiter_wakes_out_of_order_and_closes_cleanly():
    from queue import Queue
    from threading import Event

    from vllm.v1.coop.engine_core import _SlotCompletionWaiter

    class _GateEvent:
        def __init__(self) -> None:
            self._gate = Event()

        def release(self) -> None:
            self._gate.set()

        def synchronize(self) -> None:
            self._gate.wait(timeout=5.0)

    ready_q: Queue[tuple[str, int]] = Queue()
    wakeup = Event()
    wa = _SlotCompletionWaiter("a", ready_q, wakeup)
    wb = _SlotCompletionWaiter("b", ready_q, wakeup)
    try:
        ev_a = _GateEvent()
        ev_b = _GateEvent()
        wa.submit(0, ev_a)
        wb.submit(1, ev_b)
        assert not wakeup.is_set()

        # Slot B finishes before Slot A -> wakes immediately out-of-order.
        ev_b.release()
        assert wakeup.wait(timeout=2.0)
        assert ready_q.get(timeout=2.0) == ("b", 1)

        wakeup.clear()
        ev_a.release()
        assert wakeup.wait(timeout=2.0)
        assert ready_q.get(timeout=2.0) == ("a", 0)
    finally:
        wa.close()
        wb.close()
        assert not wa._thread.is_alive()
        assert not wb._thread.is_alive()


def test_coop_accepts_async_scheduling(make_config):
    cfg = make_config()
    cfg.scheduler_config.async_scheduling = True
    coop = CoopConfig(
        (SlotSpec("a", cfg),),
        8 << 30,
        max_concurrent_slots=3,
        max_concurrent_prefills=1,
        initial_kv_mode="working_set",
        vmm_chunk_bytes=16 << 20,
    )
    assert coop.slots[0].vllm_config.scheduler_config.async_scheduling is True
    assert coop.max_concurrent_slots == 3
    assert coop.max_concurrent_prefills == 1
    assert coop.initial_kv_mode == "working_set"
    assert coop.vmm_chunk_bytes == 16 << 20


def test_coop_clone_completion_output_preserves_all_fields():
    from vllm.outputs import CompletionOutput
    from vllm.v1.coop.entrypoint import clone_completion_output

    orig = CompletionOutput(
        index=0,
        text="hello",
        token_ids=[1, 2],
        cumulative_logprob=-0.5,
        logprobs=[{1: None}],  # type: ignore[list-item]
        finish_reason=None,
        weight_versions={"base": "v1"},
    )
    cloned = clone_completion_output(orig)
    assert cloned is not orig
    assert cloned.token_ids == [1, 2]
    assert cloned.token_ids is not orig.token_ids
    assert cloned.logprobs is not orig.logprobs
    assert cloned.weight_versions == {"base": "v1"}
    orig.token_ids.append(3)
    assert cloned.token_ids == [1, 2]


def test_coop_ipc_cli_flag_requires_coop_config():
    import argparse

    from vllm.entrypoints.cli.serve import ServeSubcommand

    args = argparse.Namespace(
        model_tag=None,
        coop_config=None,
        coop_ipc=True,
    )
    with pytest.raises(ValueError, match="--coop-ipc requires --coop-config"):
        ServeSubcommand.cmd(args)




