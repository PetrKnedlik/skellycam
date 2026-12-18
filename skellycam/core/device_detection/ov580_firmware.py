import logging
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

from cv2_enumerate_cameras import enumerate_cameras

from skellycam.core.camera.config.camera_config import OV580_PRODUCT_ID, OV580_VENDOR_ID
from skellycam.core.types.type_overloads import CameraBackendInt

logger = logging.getLogger(__name__)

FIRMWARE_LOADER_ENV = "PS4_CAMERA_FIRMWARE_LOADER"
LOADER_TIMEOUT_S = 30.0
CAMERA_APPEAR_TIMEOUT_S = 15.0
_lock = threading.Lock()


def load_ov580_firmware(backend_id: CameraBackendInt) -> None:
    loader = os.environ.get(FIRMWARE_LOADER_ENV)
    if not loader or platform.system() != "Windows":
        return
    with _lock:
        try:
            result = subprocess.run(
                [loader],
                cwd=Path(loader).parent,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=LOADER_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.warning(f"PS4 camera firmware loader {loader} failed: {e}")
            return
        logger.info(f"PS4 camera firmware loader: {result.stdout.strip()}")
        if "Firmware uploaded" not in result.stdout:
            return
        deadline = time.perf_counter() + CAMERA_APPEAR_TIMEOUT_S
        while time.perf_counter() < deadline:
            if any(
                camera.vid == OV580_VENDOR_ID and camera.pid == OV580_PRODUCT_ID
                for camera in enumerate_cameras(apiPreference=backend_id)
            ):
                return
            time.sleep(0.5)
        logger.warning(
            f"PS4 camera got its firmware but did not show up as a camera within {CAMERA_APPEAR_TIMEOUT_S} s"
        )
