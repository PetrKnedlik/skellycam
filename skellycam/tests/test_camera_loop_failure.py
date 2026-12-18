import logging
import multiprocessing
import time
from unittest.mock import Mock

import cv2
import pytest

from skellycam.core.camera.config.camera_config import CameraConfig
from skellycam.core.camera.opencv import opencv_camera_loop as loop_module
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import (
    LoopCamera,
)
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.camera_group.camera_status import CameraStatus
from skellycam.core.ipc.pubsub.pubsub_manager import PubSubTopicManager
from skellycam.core.types.type_overloads import TopicSubscriptionQueue


def test_lost_camera_stops_its_group_not_the_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging.Logger, "trace", logging.Logger.debug, raising=False)
    monkeypatch.setattr(loop_module, "camera_loop_update_checks", lambda **kwargs: None)
    monkeypatch.setattr(loop_module, "opencv_get_frame", lambda **kwargs: False)
    monkeypatch.setattr(loop_module, "MAX_FAIL_COUNT", 2)
    application_stop = multiprocessing.Value("b", False)
    subscription = Mock(spec=TopicSubscriptionQueue)
    ipc = CameraGroupIPC(
        group_id="failure-test",
        pubsub=Mock(spec=PubSubTopicManager),
        extracted_config_subscription=subscription,
        recording_finished_subscription=subscription,
        global_kill_flag=application_stop,
        heartbeat_timestamp=multiprocessing.Value("d", time.perf_counter()),
    )
    orchestrator = Mock(spec=CameraOrchestrator)
    orchestrator.should_grab_by_id.return_value = True
    capture = Mock(spec=cv2.VideoCapture)
    capture.isOpened.return_value = True
    camera = LoopCamera(
        config=CameraConfig(camera_id="0001", camera_index=0), status=CameraStatus()
    )

    with pytest.raises(RuntimeError, match="failed to capture a frame"):
        loop_module.run_opencv_camera_loop(
            cameras=[camera],
            cv2_video_capture=capture,
            stereo_frame=None,
            ipc=ipc,
            orchestrator=orchestrator,
            update_camera_settings_subscription=subscription,
            recording_info_subscription=subscription,
        )

    assert ipc.shutdown_camera_group_flag.value
    assert not application_stop.value
    assert camera.status.error.value
    assert camera.status.closed.value
