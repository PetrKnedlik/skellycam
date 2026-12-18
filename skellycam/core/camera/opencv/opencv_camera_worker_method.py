from skellycam.core.camera.config.camera_config import CameraConfig
from skellycam.core.camera.opencv.opencv_camera_loop import run_opencv_camera_loop
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import (
    setup_opencv_camera_loop,
    CameraSetupFailedException,
    LoopCamera,
)
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.types.type_overloads import TopicSubscriptionQueue
from skellycam.utilities.skelly_logger import get_logger

logger = get_logger(__name__)


def opencv_camera_worker_method(
    configs: list[CameraConfig],
    ipc: CameraGroupIPC,
    orchestrator: CameraOrchestrator,
    update_camera_settings_subscription: TopicSubscriptionQueue,
    shm_subscription: TopicSubscriptionQueue,
    recording_info_subscription: TopicSubscriptionQueue,
) -> None:
    camera_ids = [config.camera_id for config in configs]
    logger.trace(f"Camera {camera_ids} worker started")
    cameras = [
        LoopCamera(config=config, status=orchestrator.camera_statuses[config.camera_id])
        for config in configs
    ]
    cv2_video_capture = None

    try:
        cv2_video_capture, stereo_frame = setup_opencv_camera_loop(
            cameras=cameras,
            ipc=ipc,
            orchestrator=orchestrator,
            shm_subscription=shm_subscription,
        )

        logger.debug(f"Camera {camera_ids} frame grab loop starting...")
        run_opencv_camera_loop(
            cameras=cameras,
            cv2_video_capture=cv2_video_capture,
            stereo_frame=stereo_frame,
            ipc=ipc,
            orchestrator=orchestrator,
            update_camera_settings_subscription=update_camera_settings_subscription,
            recording_info_subscription=recording_info_subscription,
        )

    except CameraSetupFailedException as e:
        # Expected, recoverable startup failure (this camera couldn't open, or a
        # sibling in the same group failed and aborted the group's startup).
        # await_extracted_configs() already reports a clean error to the HTTP
        # caller — exit quietly instead of raising, so the parent's child
        # monitor doesn't mistake this for a crash and kill the whole backend.
        logger.error(f"Camera {camera_ids} setup failed: {e}")
    except Exception as e:
        for camera in cameras:
            camera.status.signal_error()
        logger.exception(
            f"Exception occurred when running Camera Process for Camera: {camera_ids} - {e}"
        )
        ipc.should_continue = False
        raise
    finally:
        logger.debug(
            f"Releasing camera {camera_ids} `cv2.VideoCapture` and shutting down CameraProcess"
        )
        for camera in cameras:
            camera.status.signal_closing()
        ipc.should_continue = False
        if cv2_video_capture:
            cv2_video_capture.release()
        for camera in cameras:
            if camera.shm:
                logger.trace(f"Closing camera {camera.config.camera_id} shared memory")
                camera.shm.close()  # close, don't unlink - parent will unlink
            camera.status.closed.value = True
        logger.debug(f"Camera {camera_ids} process completed")
