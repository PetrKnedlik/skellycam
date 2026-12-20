import logging
import time
from collections import deque
from typing import cast

import cv2
import numpy as np

from skellycam.core.camera.opencv.opencv_helpers.camera_loop_update_checks import (
    camera_loop_update_checks,
)
from skellycam.core.camera.opencv.opencv_helpers.create_cv2_video_capture import (
    create_cv2_video_capture,
)
from skellycam.core.camera.opencv.opencv_helpers.handle_recording_updates import (
    finish_recording,
)
from skellycam.core.camera.opencv.opencv_helpers.handle_video_recording_loop import (
    handle_video_recording,
)
from skellycam.core.camera.opencv.opencv_helpers.opencv_get_frame import (
    opencv_get_frame,
)
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import (
    LoopCamera,
)
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.ipc.shared_memory.camera_shared_memory_ring_buffer import (
    CameraSharedMemoryRingBuffer,
)
from skellycam.core.types.type_overloads import TopicSubscriptionQueue
from skellycam.utilities.wait_functions import wait_1ms, wait_10us

logger = logging.getLogger(__name__)

MAX_FAIL_COUNT = 30


def run_opencv_camera_loop(
    cameras: list[LoopCamera],
    cv2_video_capture: cv2.VideoCapture,
    stereo_frame: np.ndarray | None,
    ipc: CameraGroupIPC,
    orchestrator: CameraOrchestrator,
    update_camera_settings_subscription: TopicSubscriptionQueue,
    recording_info_subscription: TopicSubscriptionQueue,
):
    camera_ids = [camera.config.camera_id for camera in cameras]
    stereo_sides = [camera.config.stereo_side for camera in cameras]
    previous_tik = time.perf_counter_ns()

    number_of_frames_outside_acceptable_range = 0
    fail_count = 0
    frame_durations_seconds = deque(maxlen=1000)
    framerate: float | None = None  # median framerate of the past 1000
    try:
        while ipc.should_continue:
            camera_loop_update_checks(
                cameras=cameras,
                cv2_video_capture=cv2_video_capture,
                ipc=ipc,
                orchestrator=orchestrator,
                recording_info_subscription=recording_info_subscription,
                update_camera_settings_subscription=update_camera_settings_subscription,
                framerate=framerate,
            )

            if any(camera.status.should_close.value for camera in cameras):
                logger.info(f"Camera {camera_ids} received shutdown signal.")
                break
            if any(camera.status.is_paused.value for camera in cameras):
                wait_1ms()
                continue

            if not all(
                orchestrator.should_grab_by_id(camera_id=camera_id)
                for camera_id in camera_ids
            ):
                wait_10us()
                continue
            for camera in cameras:
                camera.status.grabbing_frame.value = True
            frame_success = False
            while (
                not frame_success
                and ipc.should_continue
                and fail_count < MAX_FAIL_COUNT
            ):
                fail_count += 1
                frame_success = opencv_get_frame(
                    cap=cv2_video_capture,
                    frame_rec_arrays=cast(
                        "list[np.recarray]",
                        [camera.frame_rec_array for camera in cameras],
                    ),
                    stereo_sides=stereo_sides,
                    stereo_frame=stereo_frame,
                )
                if not frame_success:
                    logger.error(
                        f"Failed to grab frame from camera {camera_ids}. Retrying..."
                    )
                    if not cv2_video_capture.isOpened():
                        raise RuntimeError(
                            f"Camera {camera_ids} shutdown unexpectedly - exiting camera loop."
                        )
                current_tik = time.perf_counter_ns()
                frame_durations_seconds.append((current_tik - previous_tik) / 1e9)
                previous_tik = current_tik
                if len(frame_durations_seconds) >= 30:
                    framerate = float(
                        1.0 / np.median(np.array(frame_durations_seconds))
                    )

            if not ipc.should_continue:
                break
            if not frame_success:
                raise RuntimeError(
                    f"Camera {camera_ids} failed to capture a frame after {MAX_FAIL_COUNT} attempts."
                )
            fail_count = 0
            frame_rec_arrays: list[np.recarray] = []
            shms: list[CameraSharedMemoryRingBuffer] = []
            for camera in cameras:
                if camera.frame_rec_array is None or camera.shm is None:
                    raise RuntimeError(
                        f"Camera {camera.config.camera_id} shared memory is not set up."
                    )
                frame_rec_arrays.append(camera.frame_rec_array)
                shms.append(camera.shm)
            # NOTE - Get `should_record` flags BEFORE unsetting 'grabbing_frame' to avoid
            # potential race-condition-generating flag setting gaps between cameras
            (should_record_frame, should_finish_recording) = (
                orchestrator.should_record_frame_number(
                    frame_number=frame_rec_arrays[0].frame_metadata.frame_number[0],
                )
            )

            for camera in cameras:
                camera.status.grabbing_frame.value = False

            for camera, frame_rec_array, shm in zip(cameras, frame_rec_arrays, shms):
                frame_rec_array.frame_metadata.timestamps.pre_copy_to_camera_shm_ns[
                    0
                ] = time.perf_counter_ns()
                shm.put_frame(frame_rec_array=frame_rec_array, overwrite=True)
                frame_rec_array.frame_metadata.timestamps.post_copy_to_camera_shm_ns[
                    0
                ] = time.perf_counter_ns()

                camera.video_recorder = handle_video_recording(
                    config=camera.config,
                    frame_rec_array=frame_rec_array,
                    ipc=ipc,
                    self_status=camera.status,
                    should_finish_recording=should_finish_recording,
                    should_record_frame=should_record_frame,
                    video_recorder=camera.video_recorder,
                    discard=bool(orchestrator.discard_recording.value),
                )
            (cv2_video_capture, number_of_frames_outside_acceptable_range) = (
                check_framerate_reset(
                    cameras=cameras,
                    cv2_video_capture=cv2_video_capture,
                    number_of_frames_outside_acceptable_range=number_of_frames_outside_acceptable_range,
                    previous_tik=previous_tik,
                )
            )
            for camera, frame_rec_array in zip(cameras, frame_rec_arrays):
                camera.frame_rec_array = initialize_frame_recarray(
                    frame_rec_array=frame_rec_array
                )

            # Last camera to increment their frame count status triggers the next frame_grab
            for camera, frame_rec_array in zip(cameras, frame_rec_arrays):
                camera.status.frame_count.value = (
                    frame_rec_array.frame_metadata.frame_number[0]
                )
            previous_tik = time.perf_counter_ns()

    except Exception as e:
        for camera in cameras:
            camera.status.signal_error()
        logger.exception(
            f"Exception occurred in camera loop for Camera: {camera_ids} - {e}"
        )
        ipc.should_continue = False
        raise
    finally:
        for camera in cameras:
            if camera.video_recorder:
                finish_recording(ipc=ipc, video_recorder=camera.video_recorder)
                logger.warning(
                    f"Camera {camera.config.camera_id} closed mid-recording!"
                )
            camera.status.connected.value = False
            camera.status.closed.value = True
        logger.debug(f"Camera {camera_ids} loop ended.")


def initialize_frame_recarray(frame_rec_array: np.recarray) -> np.recarray:
    """Initialize timestamps for a new frame"""
    # Reset all timestamps to 0
    frame_rec_array.frame_metadata.timestamps.pre_frame_grab_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.post_frame_grab_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.pre_frame_retrieve_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.post_frame_retrieve_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.pre_frame_record_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.post_frame_record_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.pre_copy_to_camera_shm_ns[0] = 0
    frame_rec_array.frame_metadata.timestamps.post_copy_to_camera_shm_ns[0] = 0

    frame_rec_array.frame_metadata.timestamps.initialized_ns[0] = time.perf_counter_ns()

    return frame_rec_array


def check_framerate_reset(
    cameras: list[LoopCamera],
    cv2_video_capture: cv2.VideoCapture,
    number_of_frames_outside_acceptable_range: int,
    previous_tik: int,
) -> tuple[cv2.VideoCapture, int]:
    # TODO - FIGURE OUT A BETTER WAY TO GET TARGET FPS
    target_frame_duration_ms = (
        30**-1
    ) * 1e3  # Convert framerate to nanoseconds per frame
    max_acceptable_frame_duration_ms = target_frame_duration_ms * 2
    frame_rec_array = cameras[0].frame_rec_array
    if frame_rec_array is None:
        raise RuntimeError(
            f"Camera {cameras[0].config.camera_id} shared memory is not set up."
        )
    if frame_rec_array.frame_metadata.frame_number[0] > 100:
        frame_duration_ms = (
            time.perf_counter_ns() - previous_tik
        ) / 1e6  # Convert to milliseconds
        if frame_duration_ms > max_acceptable_frame_duration_ms:
            number_of_frames_outside_acceptable_range += 1
        else:
            number_of_frames_outside_acceptable_range = 0
        if number_of_frames_outside_acceptable_range > 30:
            logger.warning(
                f"Camera {[camera.config.camera_id for camera in cameras]} has had {number_of_frames_outside_acceptable_range} consecutive frames that were longer than acceptable duration ({max_acceptable_frame_duration_ms:.2f}ms) - I'm not sure why this happens, but resetting camera will help, so let's do that. "
            )
            cv2_video_capture.release()
            cv2_video_capture, configs = create_cv2_video_capture(
                [camera.config for camera in cameras]
            )
            for camera, config in zip(cameras, configs):
                camera.config = config
            number_of_frames_outside_acceptable_range = 0
    return cv2_video_capture, number_of_frames_outside_acceptable_range
