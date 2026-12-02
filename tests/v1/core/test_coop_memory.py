# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.coop.memory import DeviceMemory, GlobalMemoryLedger
from vllm.v1.coop.slot import SlotMemory, SlotState

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_slot_state_transitions():
    mem = SlotMemory()
    assert mem.state is SlotState.SERVING
    with pytest.raises(ValueError, match="Invalid Coop slot state transition"):
        mem.transition(SlotState.IDLE_RECLAIMED)

    mem.transition(SlotState.DRAINING)
    mem.transition(SlotState.IDLE_RECLAIMED)
    mem.transition(SlotState.WEIGHTS_OFFLOADED)
    mem.transition(SlotState.REHYDRATING)
    mem.transition(SlotState.SERVING)


def test_global_memory_ledger_reserve_grant_shrink_and_release():
    device = DeviceMemory(
        device_free_bytes=120,
        device_total_bytes=200,
        torch_allocated_bytes=70,
        torch_reserved_bytes=80,
    )
    ledger = GlobalMemoryLedger(
        device,
        device_soft_limit_bytes=180,
        non_cache_resident_bytes=80,
        transient_peak_bytes=10,
        safety_margin_bytes=10,
    )
    assert ledger.cache_budget == 80
    assert ledger.available_cache_bytes == 80

    ledger.reserve_slot("a", 30)
    ledger.reserve_slot("b", 30)
    assert ledger.available_cache_bytes == 20

    with pytest.raises(ValueError, match="cannot reserve"):
        ledger.grant_slot("a", 25)

    ledger.shrink_slot("b", 10)
    assert ledger.available_cache_bytes == 30
    ledger.grant_slot("a", 25)
    assert ledger.snapshot().slot_bytes == {"a": 55, "b": 20}
    assert ledger.available_cache_bytes == 5

    assert ledger.release_slot("b") == 20
    assert ledger.available_cache_bytes == 25

    # Offloading weights expands cache_budget and available_cache_bytes.
    ledger.release_weight_bytes("b", 40)
    assert ledger.cache_budget == 120
    assert ledger.available_cache_bytes == 65
    assert ledger.reserve_weight_bytes("b") == 40
    assert ledger.cache_budget == 80
    assert ledger.available_cache_bytes == 25


def test_align_capacity_for_non_compact_lhbnc(monkeypatch):
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
        DeviceConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.v1.coop.config import SlotSpec
    from vllm.v1.coop.kv_cache import _align_capacity_for_non_compact
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    granule = 2 << 20  # 2 MiB
    stride = 16 << 10  # 16 KiB -> block_align = 128 blocks
    num_segments = 72  # 36 layers * 2 (K/V)
    bytes_per_block = num_segments * stride

    def make_cfg(n_blocks: int) -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=n_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=n_blocks * bytes_per_block,
                    layers=[f"layer_{i}" for i in range(36)],
                    block_stride=stride,
                    layer_stride=2 * n_blocks * stride,
                )
            ],
            kv_cache_groups=[],
        )

    replanned: list[int] = []

    def fake_plan(spec, layers, groups, budget):
        blocks = budget // bytes_per_block
        replanned.append(blocks)
        cfg = make_cfg(blocks)
        return cfg, cfg

    monkeypatch.setattr("vllm.v1.coop.kv_cache.plan_slot_kv_cache", fake_plan)
    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(enable_prefix_caching=False),
        parallel_config=ParallelConfig(distributed_executor_backend="uni"),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        ),
        scheduler_config=SchedulerConfig.default_factory(
            max_model_len=64, async_scheduling=False
        ),
    )
    spec = SlotSpec("qwen3-vl-4b", vllm_cfg)

    # 300 blocks -> rounds down to 256 (2 * 128) so every segment aligns to 2 MiB.
    w_cfg, s_cfg = _align_capacity_for_non_compact(
        spec, {}, [], make_cfg(300), make_cfg(300), granule
    )
    assert replanned == [256]
    assert w_cfg.num_blocks == 256
    assert s_cfg.num_blocks == 256
    assert (w_cfg.num_blocks * stride) % granule == 0

    # Capacity smaller than 128 blocks raises so worker falls back to LBHNC.
    with pytest.raises(ValueError, match="below granule alignment period 128"):
        _align_capacity_for_non_compact(
            spec, {}, [], make_cfg(100), make_cfg(100), granule
        )

    # Heterogeneous block strides raise so worker falls back to block-compact.
    het = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[
            KVCacheTensor(
                size=256 * bytes_per_block,
                layers=["a"],
                block_stride=16384,
                layer_stride=2 * 256 * 16384,
            ),
            KVCacheTensor(
                size=256 * bytes_per_block,
                layers=["b"],
                block_stride=32768,
                layer_stride=2 * 256 * 32768,
            ),
        ],
        kv_cache_groups=[],
    )
    with pytest.raises(ValueError, match="heterogeneous block strides"):
        _align_capacity_for_non_compact(spec, {}, [], het, het, granule)


def test_coarse_granularity_extensible_tensor_and_working_set():
    import torch

    from vllm.utils.extensible_tensor import ExtensibleTensor, granule_size

    if not torch.cuda.is_available():
        pytest.skip("Requires GPU for VMM test")
    dev = torch.device("cuda:0")
    base_g = granule_size(0)
    coarse_g = max(base_g, 16 << 20)
    buf = ExtensibleTensor(
        coarse_g * 4,
        device=dev,
        num_segments=2,
        shrinkable=True,
        min_granularity=coarse_g,
    )
    try:
        assert buf.granularity == coarse_g
        buf.resize_segments_([coarse_g, coarse_g], zero_new=True)
        assert buf.physical_bytes == 2 * coarse_g
        # Only 2 driver allocations instead of 16x 2 MiB granules!
        assert len(buf._buffer._handles) == 2
        buf.resize_segments_([2 * coarse_g, 2 * coarse_g], zero_new=True)
        assert buf.physical_bytes == 4 * coarse_g
        assert len(buf._buffer._handles) == 4
        freed = buf.shrink_segments_([coarse_g, coarse_g])
        assert freed == 2 * coarse_g
        assert buf.physical_bytes == 2 * coarse_g
    finally:
        buf.free()


