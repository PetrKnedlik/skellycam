from types import SimpleNamespace

from skellycam.core.camera.config.camera_config import OV580_PRODUCT_ID, OV580_VENDOR_ID
from skellycam.core.device_detection import ov580_firmware


def patch_loader(monkeypatch, stdout, scans):
    runs = []
    monkeypatch.setattr(ov580_firmware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        ov580_firmware.subprocess,
        "run",
        lambda *args, **kwargs: runs.append(args) or SimpleNamespace(stdout=stdout),
    )
    monkeypatch.setattr(
        ov580_firmware, "enumerate_cameras", lambda apiPreference: scans.pop(0)
    )
    monkeypatch.setattr(ov580_firmware.time, "sleep", lambda seconds: None)
    return runs


def test_no_loader_configured_runs_nothing(monkeypatch):
    monkeypatch.delenv(ov580_firmware.FIRMWARE_LOADER_ENV, raising=False)
    runs = patch_loader(monkeypatch, "", [])
    ov580_firmware.load_ov580_firmware(700)
    assert runs == []


def test_uploaded_firmware_waits_for_the_camera(monkeypatch, tmp_path):
    monkeypatch.setenv(ov580_firmware.FIRMWARE_LOADER_ENV, str(tmp_path / "loader.exe"))
    camera = SimpleNamespace(vid=OV580_VENDOR_ID, pid=OV580_PRODUCT_ID)
    scans = [[], [], [camera]]
    runs = patch_loader(
        monkeypatch, "Found OrbisEyeCam UsbBoot mode\nFirmware uploaded...", scans
    )
    ov580_firmware.load_ov580_firmware(700)
    assert len(runs) == 1 and scans == []


def test_loaded_firmware_skips_the_wait(monkeypatch, tmp_path):
    monkeypatch.setenv(ov580_firmware.FIRMWARE_LOADER_ENV, str(tmp_path / "loader.exe"))
    scans = [[]]
    runs = patch_loader(monkeypatch, "Firmware already loaded...", scans)
    ov580_firmware.load_ov580_firmware(700)
    assert len(runs) == 1 and scans == [[]]
