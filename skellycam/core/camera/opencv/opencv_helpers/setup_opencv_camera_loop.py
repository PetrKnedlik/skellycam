from dataclasses import dataclass

import cv2
import numpy as np

from skellycam.core.camera.config.camera_config import CameraConfig, OV580_FRAME_SIZE
from skellycam.core.camera.opencv.opencv_helpers.create_cv2_video_capture import (
    create_cv2_video_capture,
)
from skellycam.core.camera.opencv.opencv_helpers.create_initial_frame_recarray import (
    create_initial_frame_rec_array,
)
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.camera_group.camera_status import CameraStatus
from skellycam.core.ipc.pubsub.pubsub_manager import TopicTypes
from skellycam.core.ipc.pubsub.pubsub_topics import (
    DeviceExtractedConfigMessage,
    SetShmMessage,
)
from skellycam.core.ipc.shared_memory.camera_shared_memory_ring_buffer import (
    CameraSharedMemoryRingBuffer,
)
from skellycam.core.recorders.videos.video_recorder import VideoRecorder
from skellycam.core.types.type_overloads import TopicSubscriptionQueue
from skellycam.utilities.wait_functions import wait_10ms
from skellycam.utilities.skelly_logger import get_logger

logger = get_logger(__name__)


class CameraSetupFailedException(Exception):
    """A camera failed to open/join its group during startup.

    Expected and recoverable (bad device, camera in use, etc.) — callers should
    let the worker exit quietly rather than treating it like an unhandled crash,
    which would tear down the whole backend rather than just this camera group.
    """

    pass


@dataclass
class LoopCamera:
    config: CameraConfig
    status: CameraStatus
    shm: CameraSharedMemoryRingBuffer | None = None
    frame_rec_array: np.recarray | None = None
    video_recorder: VideoRecorder | None = None


def setup_opencv_camera_loop(
    cameras: list[LoopCamera],
    ipc: CameraGroupIPC,
    orchestrator: CameraOrchestrator,
    shm_subscription: TopicSubscriptionQueue,
) -> tuple[cv2.VideoCapture, np.ndarray | None]:
    camera_ids = [camera.config.camera_id for camera in cameras]
    # Create cv2.VideoCapture object
    try:
        cv2_video_capture, configs = create_cv2_video_capture(
            [camera.config for camera in cameras]
        )
        for camera, config in zip(cameras, configs):
            camera.config = config
            ipc.pubsub.topics[TopicTypes.EXTRACTED_CONFIG].publish(
                DeviceExtractedConfigMessage(extracted_config=config)
            )
        logger.debug(f"Camera {camera_ids} connected, awaiting shm message...")
        while (
            any(camera.shm is None for camera in cameras)
            and ipc.should_continue
            and not any(camera.status.should_close.value for camera in cameras)
        ):
            wait_10ms()
            if not shm_subscription.empty():
                shm_message: SetShmMessage = shm_subscription.get()
                if not isinstance(shm_message, SetShmMessage):
                    raise RuntimeError(
                        f"Expected SetShmMessage for camera {camera_ids}, but received {type(shm_message)}"
                    )
                for camera in cameras:
                    camera_shm_dto = shm_message.camera_group_shm_dto.camera_shm_dtos[
                        camera.config.camera_id
                    ]
                    logger.debug(
                        f"Creating camera shared memory for camera {camera.config.camera_id}..."
                    )
                    camera.shm = CameraSharedMemoryRingBuffer.recreate(
                        dto=camera_shm_dto, read_only=False
                    )
        # Ensure camera_group_shm is properly initialized before proceeding
        if any(camera.shm is None or not camera.shm.valid for camera in cameras):
            raise RuntimeError("Failed to initialize camera_group_shm")
        if not cv2_video_capture.isOpened():
            raise RuntimeError(
                f"cv2.VideoCapture for camera {camera_ids} is not opened"
            )
        for camera in cameras:
            camera.status.connected.value = True
        logger.success(f"Camera {camera_ids} ready!")
        while (
            not orchestrator.all_ready
            and ipc.should_continue
            and not any(camera.status.should_close.value for camera in cameras)
        ):
            _, _ = cv2_video_capture.read()  # Clear the buffer
            wait_10ms()
        for camera in cameras:
            camera.frame_rec_array = create_initial_frame_rec_array(
                config=camera.config, ipc=ipc
            )
        stereo_frame = None
        if cameras[0].config.stereo_side is not None:
            stereo_frame = np.zeros(
                (OV580_FRAME_SIZE[1], OV580_FRAME_SIZE[0], 3), dtype=np.uint8
            )

    except Exception as e:
        logger.exception(
            f"Failed to create cv2.VideoCapture for camera {camera_ids}: {e}"
        )
        for camera in cameras:
            camera.status.signal_error()
        # Stop only this camera group's siblings, not the whole backend.
        ipc.should_continue = False
        raise CameraSetupFailedException(
            f"Could not create cv2.VideoCapture for camera {camera_ids}"
        ) from e
    return cv2_video_capture, stereo_frame
