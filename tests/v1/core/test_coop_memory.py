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
