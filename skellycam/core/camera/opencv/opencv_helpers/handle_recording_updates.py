import logging

from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import LoopCamera
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.ipc.pubsub.pubsub_manager import TopicTypes
from skellycam.core.ipc.pubsub.pubsub_topics import RecordingInfoMessage, RecordingFinishedMessage
from skellycam.core.recorders.videos.video_recorder import VideoRecorder
from skellycam.core.types.type_overloads import TopicSubscriptionQueue
from skellycam.utilities.wait_functions import wait_1ms

logger = logging.getLogger(__name__)

def check_for_new_recording_info(cameras: list[LoopCamera],
                                 ipc: CameraGroupIPC,
                                 orchestrator: CameraOrchestrator,
                                 recording_info_subscription: TopicSubscriptionQueue,
                                 framerate: float | None = None
                                 ) -> None:

    if not recording_info_subscription.empty():
        recording_info_message = recording_info_subscription.get()
        if not isinstance(recording_info_message, RecordingInfoMessage):
            raise RuntimeError(
                f"Expected RecordingInfoMessage for camera {[camera.config.camera_id for camera in cameras]}, "
                f"but received {type(recording_info_message)}"
            )
        recording_info = recording_info_message.recording_info
        for camera in cameras:
            if camera.video_recorder is not None:
                logger.info(
                    f"New recording info received, closing recording: {camera.video_recorder.recording_info.recording_name} for camera {camera.config.camera_id}")
                finish_recording(ipc=ipc, video_recorder=camera.video_recorder)

            logger.info(
                f"Camera {camera.config.camera_id} creating recorder for recording: {recording_info.recording_name}")
            camera.video_recorder = VideoRecorder.create(
                recording_info=recording_info,
                config=camera.config,
                framerate=framerate
            )
            camera.status.recording_in_progress.value = True
        while not orchestrator.all_cameras_recording and ipc.should_continue:
            # Wait for all cameras to be ready to record before starting the recording
            wait_1ms()

def finish_recording(ipc: CameraGroupIPC,
                        video_recorder: VideoRecorder) ->  None:
    logger.debug(f"Camera {video_recorder.camera_id} finishing recording: {video_recorder.recording_info.recording_name}")
    frame_metadatas = video_recorder.finish_and_close()
    ipc.pubsub.topics[TopicTypes.RECORDING_FINISHED].publish(RecordingFinishedMessage(
        recording_info=video_recorder.recording_info,
        frame_metadatas=frame_metadatas,
    ))
    video_recorder = None
    return video_recorder 