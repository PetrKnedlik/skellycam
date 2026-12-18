import pytest

from skellycam.core.recorders.videos.recording_info import RecordingInfo


def test_deletes_recording_folder(tmp_path):
    (tmp_path / "take" / "synchronized_videos").mkdir(parents=True)
    info = RecordingInfo(recording_directory=str(tmp_path), recording_name="take")
    assert info.delete_recording_folder() == str(tmp_path / "take")
    assert not (tmp_path / "take").exists()
    assert info.delete_recording_folder() is None


@pytest.mark.parametrize("name", ["", ".", "..", "take/sub"])
def test_refuses_anything_but_one_folder_inside_the_directory(tmp_path, name):
    (tmp_path / "take" / "sub").mkdir(parents=True)
    with pytest.raises(ValueError):
        RecordingInfo(
            recording_directory=str(tmp_path / "take"), recording_name=name
        ).delete_recording_folder()
    assert (tmp_path / "take" / "sub").exists()


def test_refuses_folder_holding_other_recordings(tmp_path):
    (tmp_path / "recordings" / "old_take" / "synchronized_videos").mkdir(parents=True)
    info = RecordingInfo(recording_directory=str(tmp_path), recording_name="recordings")
    with pytest.raises(ValueError):
        info.delete_recording_folder()
    assert (tmp_path / "recordings" / "old_take").exists()
