# Backlog

## Review leftovers (staged typing cleanup, 2026-12-19)

- [ ] `opencv_apply_config.py` `should_apply_capture_fourcc`: `or initial_config` is redundant (`should_apply_resolution` already covers it) — delete the line.
- [ ] `camera_group.py` `finalize_recording`: `if message is not None` filter is dead after the `all(isinstance(..., RecordingFinishedMessage))` check — delete.
- [ ] `camera_group_shared_memory.py`: `_frame_recarray_cache` is never written, so it never caches — delete it and the branch, keep `frame_recarrays = frame_recarrays or {}`.
- [ ] Diagnostics import private APIs (`polars._typing.ParquetCompression`, `multiprocessing.connection._ConnectionBase`) — may break on upgrade; use `str` / `Connection`.

## Failing tests on HEAD (21 failed, 4 errors; none caused by the typing cleanup)

- [ ] `tests/conftest.py` never calls `configure_logging()` → no `.success`/`.api` levels, no websocket log queue (`LogsTopic()` raises). ~12 tests (pubsub, websocket, shutdown). Fix: session autouse fixture `configure_logging(LogLevels.TRACE, use_file_handler=False)`.
- [ ] Beartype (`beartype_this_package()`) rejects `MagicMock` for `WorkerRegistry` / stats `recarray` (`test_camera_group_manager.py`, `test_camera_router.py::test_stop_recording`). Fix: `MagicMock(spec=WorkerRegistry)`, real tiny recarray.
- [ ] `test_camera_config_extended.py::TestValidateCameraConfigs` expects `TypeError`, beartype raises `BeartypeCallHintParamViolation` first — expect that, or drop the manual type checks.
- [ ] `time_unit_conversion.ms_to_ns` hint says `int`, returns float (hidden by `# type: ignore`); used only by its own tests — delete it with its tests, or `round(ms * 1e6)` for scalars.
- [ ] `tests/mocks/camera_mock.py::MockVideoCapture.set` hint `value: float` rejects int `1920` — `float | int`.
- [ ] `test_frontend_payload_and_recording.py:189` asserts `idx0`, filenames now use `idx-0` — update assertion.
