import multiprocessing
from unittest.mock import AsyncMock, MagicMock

import pytest

from skellycam.core.camera.config.camera_config import CameraConfig
from skellycam.core.camera_group.camera_group import CameraGroup
from skellycam.core.camera_group.camera_group_manager import CameraGroupManager
from skellycam.core.ipc.process_management.worker_registry import WorkerRegistry


@pytest.mark.asyncio
@pytest.mark.parametrize("close_error", [None, RuntimeError("stuck camera process")])
async def test_stopped_group_is_rebuilt_on_next_connect(close_error: Exception | None) -> None:
    manager = CameraGroupManager(global_kill_flag=multiprocessing.Value("b", False),
                                 worker_registry=MagicMock(spec=WorkerRegistry))
    dead_group = MagicMock(spec=CameraGroup)
    dead_group.id = "dead"
    dead_group.camera_ids = ["0001"]
    dead_group.ipc = MagicMock()
    dead_group.ipc.shutdown_camera_group_flag.value = True
    dead_group.close = AsyncMock(side_effect=close_error)
    manager.camera_groups["dead"] = dead_group
    manager.camera_group_framerate_subscriptions["dead"] = MagicMock()
    new_group = MagicMock(spec=CameraGroup)
    manager.create_and_start_camera_group = AsyncMock(return_value=new_group)
    configs = {"0001": CameraConfig(camera_id="0001", camera_index=0)}

    assert await manager.create_or_update_camera_group(configs) is new_group

    dead_group.close.assert_awaited_once()
    assert "dead" not in manager.camera_groups
    assert "dead" not in manager.camera_group_framerate_subscriptions
    manager.create_and_start_camera_group.assert_awaited_once_with(configs)
