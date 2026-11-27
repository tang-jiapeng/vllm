# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from threading import Lock, get_ident
from traceback import clear_frames

import torch

from vllm import envs
from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    model_parallel_is_initialized,
)
from vllm.ir import enable_torch_wrap
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.coop.config import CoopConfig, SlotSpec
from vllm.v1.coop.slot import WorkerModelSlot
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
    reset_workspace_manager,
    use_workspace_lane,
)

logger = init_logger(__name__)
_runtime_lock = Lock()


@contextmanager
def use_slot_context(spec: SlotSpec, lane_id: int) -> Iterator[None]:
    """Activate the slot configuration and workspace lane."""
    with set_current_vllm_config(spec.vllm_config), use_workspace_lane(lane_id):
        yield


class CoopMultiModelWorker:
    """Load the slots into one GPU runtime owned by the creating thread."""

    def __init__(self, config: CoopConfig) -> None:
        if envs.VLLM_ENABLE_STARTUP_PLAN:
            raise ValueError("Coop requires VLLM_ENABLE_STARTUP_PLAN=0")
        if not _runtime_lock.acquire(blocking=False):
            raise RuntimeError("A Coop worker already owns the GPU runtime")

        self._owner_thread = get_ident()
        self._cleanup = ExitStack()
        self._cleanup.callback(_runtime_lock.release)
        self.slots: dict[str, WorkerModelSlot] = {}
        try:
            if (
                torch.distributed.is_initialized()
                or model_parallel_is_initialized()
                or is_workspace_manager_initialized()
            ):
                raise RuntimeError("Coop requires an uninitialized process runtime")
            self._init_runtime(config)
            self._load_slots(config)
        except BaseException as error:
            # A loader can fail before assigning its model to the runner.
            clear_frames(error.__traceback__)
            try:
                self._cleanup.close()
            except Exception:
                logger.exception("Failed to clean up Coop worker initialization")
            raise

    def _init_runtime(self, config: CoopConfig) -> None:
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

        if not current_platform.is_cuda_alike():
            raise RuntimeError("Coop requires a CUDA or ROCm platform")

        first = config.slots[0].vllm_config
        assigned = first.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            visible = [
                current_platform.visible_device_id_to_physical_device_id(index)
                for index in range(torch.accelerator.device_count())
            ]
            if assigned[0] not in visible:
                raise ValueError(f"Assigned physical GPU {assigned[0]} is not visible")
            set_assigned_physical_gpu_ids(assigned)
        device_index = current_platform.logical_device_id_to_visible_device_id(0)
        self.device = torch.device("cuda", device_index)
        self._cleanup.enter_context(torch.accelerator.device_index(device_index))
        for spec in config.slots:
            current_platform.check_if_supports_dtype(
                spec.vllm_config.model_config.dtype
            )

        self._cleanup.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        torch.set_float32_matmul_precision(envs.VLLM_FLOAT32_MATMUL_PRECISION)

        self._cleanup.enter_context(first.kernel_config.ir_op_priority.set_priority())
        self._cleanup.enter_context(
            enable_torch_wrap(first.compilation_config.ir_enable_torch_wrap)
        )

        # Register cleanup before creating groups so a partial init is covered.
        self._cleanup.callback(cleanup_dist_env_and_memory)
        with set_current_vllm_config(first):
            init_worker_distributed_environment(
                first,
                rank=0,
                distributed_init_method=get_file_store_init_method(),
                local_rank=0,
                backend=current_platform.dist_backend,
            )
        init_workspace_manager(self.device, num_ubatches=1, num_lanes=len(config.slots))
        self._cleanup.callback(reset_workspace_manager)

    def _load_slots(self, config: CoopConfig) -> None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        self._cleanup.callback(self.slots.clear)
        for lane_id, spec in enumerate(config.slots):
            with use_slot_context(spec, lane_id):
                set_random_seed(spec.vllm_config.model_config.seed)
                runner = GPUModelRunner(spec.vllm_config, self.device)
                slot = WorkerModelSlot(spec, lane_id, runner)
                self._cleanup.callback(_shutdown_slot, slot)
                logger.info(
                    "Loading Coop slot %r on workspace lane %d", spec.model_id, lane_id
                )
                runner.load_model()
                self.slots[spec.model_id] = slot

    def close(self) -> None:
        """Release the runners and shared runtime after all slot work stops."""
        if get_ident() != self._owner_thread:
            raise RuntimeError("Coop worker must be closed by its owner thread")
        self._cleanup.close()


def _shutdown_slot(slot: WorkerModelSlot) -> None:
    from vllm.model_executor.model_loader.base_loader import unbind_model_loader

    with use_slot_context(slot.spec, slot.lane_id):
        runner = slot.model_runner
        unbind_model_loader(getattr(runner, "model", None))
        runner.shutdown()
