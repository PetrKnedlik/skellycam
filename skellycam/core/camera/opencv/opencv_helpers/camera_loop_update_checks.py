import logging

import cv2

from skellycam.core.camera.config.camera_config import CameraConfig
from skellycam.core.camera.opencv.opencv_helpers.check_for_new_config import check_for_new_config
from skellycam.core.camera.opencv.opencv_helpers.handle_recording_updates import check_for_new_recording_info
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import LoopCamera
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.camera_group.camera_status import CameraStatus
from skellycam.core.types.type_overloads import TopicSubscriptionQueue

logger = logging.getLogger(__name__)


def camera_loop_update_checks(cameras: list[LoopCamera],
                              cv2_video_capture: cv2.VideoCapture,
                              ipc: CameraGroupIPC,
                              orchestrator: CameraOrchestrator,
                              recording_info_subscription: TopicSubscriptionQueue,
                              update_camera_settings_subscription: TopicSubscriptionQueue,
                              framerate: float | None = None
                              ) -> None:
    check_for_new_recording_info(cameras=cameras,
                                 ipc=ipc,
                                 orchestrator=orchestrator,
                                 recording_info_subscription=recording_info_subscription,
                                 framerate=framerate)

    check_for_new_config(cameras=cameras,
                         cv2_video_capture=cv2_video_capture,
                         ipc=ipc,
                         update_camera_settings_subscription=update_camera_settings_subscription)

    for camera in cameras:
        check_camera_should_pause(config=camera.config,
                                  ipc=ipc,
                                  self_status=camera.status)


def check_camera_should_pause(config: CameraConfig,
                              ipc: CameraGroupIPC,
                              self_status: CameraStatus) -> CameraStatus:
    if self_status.should_pause.value:
        if not self_status.is_paused.value:
            logger.trace(f"Pausing camera {config.camera_id}...")
            self_status.is_paused.value = True
    else:
        if self_status.is_paused.value:
            logger.trace(f"Resuming camera {config.camera_id}...")
            self_status.is_paused.value = False
    return self_status

