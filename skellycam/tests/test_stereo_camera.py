"""PS4/PSVR (OV580) side-by-side stereo camera served as two live cameras."""

import hashlib
import inspect
import queue
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from cv2_enumerate_cameras.camera_info import CameraInfo

from skellycam.core.camera.config.camera_config import (
    CameraConfig,
    OV580_FRAME_SIZE,
    OV580_GAIN,
    OV580_LENS_SIZE,
    OV580_PRODUCT_ID,
    OV580_VENDOR_ID,
    crop_ov580_lens,
    validate_camera_configs,
)
from skellycam.core.camera.opencv.opencv_helpers import (
    check_for_new_config as check_module,
)
from skellycam.core.camera.opencv.opencv_helpers import opencv_apply_config
from skellycam.core.camera.opencv.opencv_helpers.opencv_get_frame import (
    opencv_get_frame,
)
from skellycam.core.camera.opencv.opencv_helpers.setup_opencv_camera_loop import (
    LoopCamera,
)
from skellycam.core.camera_group.camera_status import CameraStatus
from skellycam.core.ipc.pubsub.pubsub_manager import TopicTypes
from skellycam.core.ipc.pubsub.pubsub_topics import UpdateCamerasSettingsMessage
from skellycam.core.device_detection import detect_cameras_devices, ov580_firmware
from skellycam.core.types.frame_dtype_factories import create_frame_dtype


def _old_camera_id(path: str) -> str:
    return format(
        int.from_bytes(hashlib.sha256(path.encode()).digest()[:2], "big"), "04x"
    )


def _synthetic_stereo_frame() -> np.ndarray:
    width, height = OV580_FRAME_SIZE
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, 48:1328] = 1
    frame[:, 1328:2608] = 2
    frame[800:] = 9
    return frame


class _FakeStereoCapture:
    def grab(self) -> bool:
        return True

    def retrieve(self, image: np.ndarray, flag=None):
        image[:] = _synthetic_stereo_frame()
        return True, image


def test_detection_splits_ov580_and_keeps_normal_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    infos = [
        CameraInfo(
            0, "Logitech C920", "usb#vid_046d&pid_0825", 0x046D, 0x0825, cv2.CAP_DSHOW
        ),
        CameraInfo(
            1,
            "USB Camera-OV580",
            "usb#vid_05a9&pid_058b",
            OV580_VENDOR_ID,
            OV580_PRODUCT_ID,
            cv2.CAP_DSHOW,
        ),
    ]
    monkeypatch.delenv(ov580_firmware.FIRMWARE_LOADER_ENV, raising=False)
    monkeypatch.setattr(
        detect_cameras_devices, "enumerate_cameras", lambda apiPreference: infos
    )

    cameras = detect_cameras_devices.detect_available_cameras(backend_id=cv2.CAP_DSHOW)
    assert infos[0].path is not None and infos[1].path is not None

    assert [(c.index, c.stereo_side) for c in cameras] == [
        (0, None),
        (1, "L"),
        (1, "R"),
    ]
    assert cameras[0].camera_id == _old_camera_id(infos[0].path)
    stereo_base = _old_camera_id(infos[1].path)
    assert [cameras[1].camera_id, cameras[2].camera_id] == [
        stereo_base + "L",
        stereo_base + "R",
    ]


def test_crop_lenses_from_side_by_side_frame() -> None:
    frame = _synthetic_stereo_frame()
    left = crop_ov580_lens(frame, "L")
    right = crop_ov580_lens(frame, "R")
    assert left.shape == right.shape == (OV580_LENS_SIZE[1], OV580_LENS_SIZE[0], 3)
    assert (left == 1).all()
    assert (right == 2).all()


def test_stereo_grab_fills_both_cameras_in_lockstep() -> None:
    configs = [CameraConfig(camera_id=f"abcd{side}", camera_index=1) for side in "LR"]
    rec_arrays = []
    for config in configs:
        rec_array = np.recarray(1, dtype=create_frame_dtype(config))
        rec_array.frame_metadata.camera_info[0] = config.to_frame_camera_info()
        rec_array.frame_metadata.frame_number[0] = -1
        rec_arrays.append(rec_array)
    stereo_frame = np.zeros(
        (OV580_FRAME_SIZE[1], OV580_FRAME_SIZE[0], 3), dtype=np.uint8
    )

    # unwrap skips beartype's cv2.VideoCapture check; subclassing cv2.VideoCapture corrupts memory
    assert inspect.unwrap(opencv_get_frame)(
        cap=_FakeStereoCapture(),
        frame_rec_arrays=rec_arrays,
        stereo_sides=[config.stereo_side for config in configs],
        stereo_frame=stereo_frame,
    )

    left, right = rec_arrays
    assert (
        left.frame_metadata.frame_number[0] == right.frame_metadata.frame_number[0] == 0
    )
    assert left.frame_metadata.timestamps[0] == right.frame_metadata.timestamps[0]
    assert left.frame_metadata.timestamps.post_frame_grab_ns[0] > 0
    assert (left.image[0][100:] == 1).all()
    assert (right.image[0][100:] == 2).all()


def test_stereo_grab_serves_one_lens_alone() -> None:
    config = CameraConfig(camera_id="abcdR", camera_index=1)
    validate_camera_configs({config.camera_id: config})
    rec_array = np.recarray(1, dtype=create_frame_dtype(config))
    rec_array.frame_metadata.camera_info[0] = config.to_frame_camera_info()
    rec_array.frame_metadata.frame_number[0] = -1
    stereo_frame = np.zeros(
        (OV580_FRAME_SIZE[1], OV580_FRAME_SIZE[0], 3), dtype=np.uint8
    )

    assert inspect.unwrap(opencv_get_frame)(
        cap=_FakeStereoCapture(),
        frame_rec_arrays=[rec_array],
        stereo_sides=[config.stereo_side],
        stereo_frame=stereo_frame,
    )

    assert rec_array.frame_metadata.frame_number[0] == 0
    assert (rec_array.image[0][100:] == 2).all()


def test_stereo_config_side_and_resolution_from_id() -> None:
    config = CameraConfig(camera_id="abcdR", camera_index=3)
    assert config.stereo_side == "R"
    assert (config.resolution.width, config.resolution.height) == OV580_LENS_SIZE
    assert (
        config.device_resolution.width,
        config.device_resolution.height,
    ) == OV580_FRAME_SIZE
    assert config.device_fourcc == "YUY2"
    assert CameraConfig(camera_id="cam1", camera_index=3).stereo_side is None


def test_validation_accepts_only_a_stereo_pair_sharing_an_index() -> None:
    pair = {
        cid: CameraConfig(camera_id=cid, camera_index=1) for cid in ("abcdL", "abcdR")
    }
    validate_camera_configs(
        {**pair, "cam0": CameraConfig(camera_id="cam0", camera_index=0)}
    )

    with pytest.raises(ValueError, match="unique"):
        validate_camera_configs(
            {
                "abcdL": CameraConfig(camera_id="abcdL", camera_index=1),
                "cam1": CameraConfig(camera_id="cam1", camera_index=1),
            }
        )
    with pytest.raises(ValueError, match="unique"):
        validate_camera_configs(
            {
                cid: CameraConfig(camera_id=cid, camera_index=1)
                for cid in ("abcdL", "dcbaL")
            }
        )


class _FakeSettingsCapture:
    def __init__(self) -> None:
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: OV580_FRAME_SIZE[0],
            cv2.CAP_PROP_FRAME_HEIGHT: OV580_FRAME_SIZE[1],
            cv2.CAP_PROP_EXPOSURE: -6,
            cv2.CAP_PROP_FPS: 30,
        }

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0)

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True


def test_stereo_settings_update_keeps_both_sides_in_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module, name in [
        (check_module, "apply_camera_configuration"),
        (check_module, "extract_config_from_cv2_capture"),
        (opencv_apply_config, "extract_config_from_cv2_capture"),
        (opencv_apply_config, "_apply_exposure"),
    ]:
        monkeypatch.setattr(module, name, inspect.unwrap(getattr(module, name)))
    monkeypatch.setattr(
        opencv_apply_config.logger, "trace", lambda *args, **kwargs: None, raising=False
    )
    capture = _FakeSettingsCapture()
    published = []
    ipc = SimpleNamespace(
        pubsub=SimpleNamespace(
            topics={
                TopicTypes.EXTRACTED_CONFIG: SimpleNamespace(
                    publish=lambda message: published.append(message.extracted_config)
                )
            }
        )
    )
    cameras = []
    for side in "LR":
        config = CameraConfig(
            camera_id=f"abcd{side}", camera_index=1, exposure_mode="MANUAL", exposure=-6
        )
        rec_array = np.recarray(1, dtype=create_frame_dtype(config))
        cameras.append(
            LoopCamera(config=config, status=CameraStatus(), frame_rec_array=rec_array)
        )
    left, right = cameras
    subscription = queue.Queue()

    def send(**exposures: int) -> None:
        published.clear()
        subscription.put(
            UpdateCamerasSettingsMessage(
                requested_configs={
                    f"abcd{side}": CameraConfig(
                        camera_id=f"abcd{side}",
                        camera_index=1,
                        exposure_mode="MANUAL",
                        exposure=value,
                    )
                    for side, value in exposures.items()
                }
            )
        )
        inspect.unwrap(check_module.check_for_new_config)(
            cameras=cameras,
            cv2_video_capture=capture,
            ipc=ipc,
            update_camera_settings_subscription=subscription,
        )

    send(L=-6, R=-8)
    assert capture.props[cv2.CAP_PROP_EXPOSURE] == -8
    assert left.config.exposure == right.config.exposure == -8
    assert sorted((c.camera_id, c.exposure) for c in published) == [
        ("abcdL", -8),
        ("abcdR", -8),
    ]
    assert (
        left.frame_rec_array.frame_metadata.camera_info[0]
        == left.config.to_frame_camera_info()
    )

    send(L=-6)
    assert capture.props[cv2.CAP_PROP_EXPOSURE] == -6
    assert left.config.exposure == right.config.exposure == -6
    assert [c.camera_id for c in published] == ["abcdL"]
    assert not left.status.updating.value and not right.status.updating.value


class _FakeOpenCapture:
    def __init__(self, *args: object) -> None:
        self.props: dict[int, float] = {}
        self.calls: list[str | int] = []
        _opened.append(self)

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        self.calls.append(prop)
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0)

    def read(self, image=None):
        self.calls.append("read")
        return True, np.zeros((808, 3448, 3), dtype=np.uint8)


_opened: list[_FakeOpenCapture] = []


class _Cv2WithFakeCapture:
    VideoCapture = _FakeOpenCapture

    def __getattr__(self, name: str):
        return getattr(cv2, name)


@pytest.mark.parametrize(
    "camera_id,expected_gain", [("abcdL", OV580_GAIN), ("0001", None)]
)
def test_gain_is_raised_only_for_the_stereo_camera(
    monkeypatch: pytest.MonkeyPatch, camera_id, expected_gain
) -> None:
    from skellycam.core.camera.opencv.opencv_helpers import (
        create_cv2_video_capture as module,
    )

    _opened.clear()
    monkeypatch.setattr(module, "cv2", _Cv2WithFakeCapture())
    monkeypatch.setattr(
        module,
        "apply_camera_configuration",
        lambda cv2_vid_capture, prior_config, config: config,
    )
    inspect.unwrap(module.create_cv2_video_capture)(
        [CameraConfig(camera_id=camera_id, camera_index=1)]
    )
    assert _opened[0].props.get(cv2.CAP_PROP_GAIN) == expected_gain
    if expected_gain is not None:
        assert _opened[0].calls.index("read") < _opened[0].calls.index(
            cv2.CAP_PROP_GAIN
        )
