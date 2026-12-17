import logging

import cv2

from skellycam.core.camera.opencv.opencv_helpers.opencv_apply_config import apply_camera_configuration
from skellycam.core.camera.opencv.opencv_helpers.opencv_extract_config import extract_config_from_cv2_capture
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import LoopCamera
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.ipc.pubsub.pubsub_manager import TopicTypes
from skellycam.core.ipc.pubsub.pubsub_topics import UpdateCamerasSettingsMessage, DeviceExtractedConfigMessage

logger = logging.getLogger(__name__)

def check_for_new_config(cameras: list[LoopCamera],
                         cv2_video_capture: cv2.VideoCapture,
                         ipc: CameraGroupIPC,
                         update_camera_settings_subscription) -> None:
    if not update_camera_settings_subscription.empty():
        camera_ids = [camera.config.camera_id for camera in cameras]
        logger.debug(
            f"Camera {camera_ids} received update_camera_settings_subscription message")
        update_message = update_camera_settings_subscription.get()
        if not isinstance(update_message, UpdateCamerasSettingsMessage):
            raise RuntimeError(
                f"Expected UpdateCamerasSettingsMessage for camera {camera_ids}, "
                f"but received {type(update_message)}"
            )
        applied_config = None
        for camera in cameras:
            if camera.config.camera_id not in update_message.requested_configs:
                continue
            camera.status.updating.value = True
            applied_config = apply_camera_configuration(cv2_vid_capture=cv2_video_capture,
                                                        prior_config=camera.config,
                                                        config=update_message.requested_configs[camera.config.camera_id], )
            camera.config = applied_config
        if applied_config is None:
            return
        for camera in cameras:
            if len(cameras) > 1:
                # L and R share one device, so every side reports what the last applied side set
                camera.config = extract_config_from_cv2_capture(cv2_capture=cv2_video_capture,
                                                                camera_index=camera.config.camera_index,
                                                                camera_id=camera.config.camera_id,
                                                                camera_name=camera.config.camera_name,
                                                                exposure_mode=applied_config.exposure_mode,
                                                                rotation=camera.config.rotation,
                                                                stereo_side=camera.config.stereo_side)
            # Update the slim per-frame camera info in the recarray
            camera.frame_rec_array.frame_metadata.camera_info[0] = camera.config.to_frame_camera_info()
            if camera.config.camera_id in update_message.requested_configs:
                ipc.pubsub.topics[TopicTypes.EXTRACTED_CONFIG].publish(
                    DeviceExtractedConfigMessage(extracted_config=camera.config))
                camera.status.updating.value = False
