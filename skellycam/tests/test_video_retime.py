from pathlib import Path

import cv2
import numpy as np

from skellycam.core.recorders.videos.video_recorder import retime_video


def test_retime_video_keeps_frames_and_sets_fps(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 40.0, (64, 48))
    frames = [np.full((48, 64, 3), i * 8, dtype=np.uint8) for i in range(30)]
    for frame in frames:
        writer.write(frame)
    writer.release()

    retime_video(path, 27.9)

    capture = cv2.VideoCapture(str(path))
    assert abs(capture.get(cv2.CAP_PROP_FPS) - 27.9) < 0.01
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == len(frames)
    assert list(tmp_path.iterdir()) == [path]


def test_retime_video_leaves_avi_untouched(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 40.0, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    before = path.read_bytes()

    retime_video(path, 27.9)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
