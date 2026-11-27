# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import LlamaConfig

from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.slot import RequestRegistry
from vllm.v1.coop.worker import CoopMultiModelWorker, use_slot_context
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

    def make(dtype="float16", *, cache_config=None, gpu_ids=None):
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
            scheduler_config=SchedulerConfig.default_factory(
                max_model_len=64, async_scheduling=False
            ),
        )
        # Construct on the host platform, then validate the intended GPU config.
        native.device_config = DeviceConfig(device="cuda")
        return native

    return make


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
        ("model_config", "enforce_eager", False, "requires enforce_eager"),
        ("scheduler_config", "async_scheduling", True, "native synchronous scheduler"),
        ("cache_config", "enable_prefix_caching", True, "prefix caching disabled"),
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
