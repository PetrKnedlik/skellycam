import logging
import os
import signal
import sys
import tempfile
import time
from copy import copy
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from skellycam.core.camera.config.camera_config import CameraConfig
from skellycam.core.recorders.videos.fourcc_codec_helpers import (
    FOURCC_TO_EXTENSION,
    PYAV_H264_FOURCC,
    resolve_writer_fourcc,
)
from skellycam.core.recorders.videos.recording_info import RecordingInfo
from skellycam.core.types.type_overloads import CameraIdString
from skellycam.core.recorders.videos.pyav_video_writer import PyavVideoWriter


logger = logging.getLogger(__name__)


@dataclass
class VideoRecorder:
    camera_id: CameraIdString
    camera_index: int
    video_file_path: str
    video_image_shape: tuple[int, int]  # (width, height) as per OpenCV convention
    framerate: float
    writer_fourcc: str
    recording_info: RecordingInfo
    video_frame_metadata: list[np.recarray] = field(default_factory=list)
    previous_frame_number: int | None = None
    video_writer: cv2.VideoWriter | PyavVideoWriter | None = None

    @property
    def any_data_saved(self) -> bool:
        return self.previous_frame_number is not None

    @classmethod
    def create(
        cls,
        recording_info: RecordingInfo | None,
        config: CameraConfig,
        framerate: float | None = None,
    ) -> "VideoRecorder":
        if recording_info is None:
            recording_info = RecordingInfo.create_temp()

        video_image_shape: tuple[int, int]
        if config.rotation.value == -1 or config.rotation.value == cv2.ROTATE_180:
            video_image_shape = (config.resolution.width, config.resolution.height)
        else:
            video_image_shape = (config.resolution.height, config.resolution.width)

        # Resolve a codec that actually works on this platform
        working_fourcc = resolve_writer_fourcc(
            requested_fourcc=config.writer_fourcc,
            frame_size=video_image_shape,
        )

        # Build the video file path using the working codec's extension
        ext = FOURCC_TO_EXTENSION.get(working_fourcc, "avi")
        if not ext == config.video_file_extension:
            logger.warning(
                f"Resolved codec ({working_fourcc} and extension ({ext})) do not match config defined codec ({config.writer_fourcc} and {config.video_file_extension}) — using resolved codec and extension"
            )

        video_file_path = recording_info.video_file_path_from_camera_config(
            config=config, extension=ext
        )
        Path(video_file_path).parent.mkdir(parents=True, exist_ok=True)

        logger.debug(
            f"Created VideoSaver for camera {config.camera_index} "
            f"with codec={working_fourcc}, path={video_file_path}"
        )
        instance = cls(
            camera_id=config.camera_id,
            camera_index=config.camera_index,
            video_file_path=video_file_path,
            video_image_shape=video_image_shape,
            framerate=config.framerate if framerate is None else framerate,
            writer_fourcc=working_fourcc,
            recording_info=recording_info,
        )
        instance._initialize_video_writer()
        return instance

    def record_frame(self, frame: np.recarray) -> np.ndarray:
        video_writer = self.video_writer
        if video_writer is None or not video_writer.isOpened():
            raise RuntimeError("VideoWriter not open (before adding frame)!")

        self._validate_frame_number(frame)
        if frame.frame_metadata.camera_info.rotation != -1:
            image = cv2.rotate(
                frame.image[0],
                frame.frame_metadata.camera_info.rotation[0],
            )
        else:
            image = frame.image[0]
        self._validate_image_shape(image)

        frame.frame_metadata.timestamps.pre_frame_record_ns[0] = time.perf_counter_ns()
        video_writer.write(image)
        frame.frame_metadata.timestamps.post_frame_record_ns[0] = time.perf_counter_ns()

        self.previous_frame_number = frame.frame_metadata.frame_number[0]
        if not video_writer.isOpened():
            raise RuntimeError("VideoWriter not open (after adding frame)!")
        self.video_frame_metadata.append(copy(frame.frame_metadata))
        return frame.frame_metadata.frame_number

    def finish_and_close(self, discard: bool = False) -> list[np.recarray]:
        logger.debug(f"Finishing and closing VideoSaver for camera {self.camera_id}")
        self.close(discard=discard)
        return self.video_frame_metadata

    def _initialize_video_writer(self) -> None:
        if self.writer_fourcc == PYAV_H264_FOURCC:
            self.video_writer = PyavVideoWriter(
                path=self.video_file_path,
                fps=self.framerate,
                width=self.video_image_shape[0],
                height=self.video_image_shape[1],
            )
        else:
            self.video_writer = cv2.VideoWriter(
                self.video_file_path,
                cv2.VideoWriter.fourcc(*self.writer_fourcc),
                self.framerate,
                self.video_image_shape,
            )
        if not self.video_writer.isOpened():
            raise RuntimeError(
                f"Failed to open video writer for camera {self.camera_index} "
                f"with codec={self.writer_fourcc}, path={self.video_file_path}"
            )
        logger.debug(
            f"Initialized VideoRecorder for camera {self.camera_index} "
            f"- Video file will be saved to {self.video_file_path}"
        )

    def _validate_image_shape(self, image: np.ndarray) -> None:
        image_video_shape = (image.shape[1], image.shape[0])
        if image_video_shape != self.video_image_shape:
            raise ValueError(
                f"Frame shape ({image_video_shape}) does not match "
                f"expected shape ({self.video_image_shape})"
            )

    def _validate_frame_number(self, frame: np.recarray) -> None:
        if self.previous_frame_number is not None:
            if frame.frame_metadata.frame_number[0] != self.previous_frame_number + 1:
                raise ValueError(
                    f"Frame numbers for camera {self.camera_id} are not consecutive! "
                    f"Previous: {self.previous_frame_number}, "
                    f"Current: {frame.frame_metadata.frame_number[0]}"
                )

    def close(self, discard: bool = False) -> None:
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            if discard:
                return
            measured = self._measured_framerate()
            if measured is not None and abs(measured - self.framerate) > 0.01:
                logger.info(
                    f"Camera {self.camera_id} - setting video fps {self.framerate:.3f} -> measured {measured:.3f}"
                )
                try:
                    retime_video(Path(self.video_file_path), measured)
                except Exception:
                    logger.exception(
                        f"Camera {self.camera_id} - could not set video fps, keeping {self.framerate:.3f}"
                    )
            logger.info(
                f"Camera {self.camera_id} - Video file saved to {self.video_file_path}"
            )

    def _measured_framerate(self) -> float | None:
        if len(self.video_frame_metadata) < 2:
            return None
        first = self.video_frame_metadata[0].timestamps.post_frame_grab_ns[0]
        last = self.video_frame_metadata[-1].timestamps.post_frame_grab_ns[0]
        if last <= first:
            return None
        return (len(self.video_frame_metadata) - 1) * 1e9 / float(last - first)


def retime_video(path: Path, fps: float) -> None:
    if path.suffix.lower() != ".mp4":
        return
    import av

    tmp = path.with_name(f"{path.stem}.retime{path.suffix}")
    try:
        with av.open(str(path)) as src, av.open(str(tmp), "w") as dst:
            source = src.streams.video[0]
            if source.time_base is None or source.average_rate is None:
                raise ValueError(f"{path.name} has no time base or frame rate")
            target = dst.add_stream_from_template(source)
            time_base = (
                source.time_base * source.average_rate / Fraction(fps)
            ).limit_denominator(1 << 20)
            for packet in src.demux(source):
                if packet.dts is None:
                    continue
                packet.stream = target
                packet.time_base = time_base
                dst.mux(packet)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
