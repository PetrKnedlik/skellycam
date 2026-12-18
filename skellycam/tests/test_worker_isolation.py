import multiprocessing
from multiprocessing.sharedctypes import Synchronized
import time

import pytest

from skellycam.core.ipc.process_management.managed_worker import WorkerMode
from skellycam.core.ipc.process_management.worker_registry import WorkerRegistry


def _wait_for_stop(stop: Synchronized) -> None:
    while not stop.value:
        time.sleep(0.01)


def _crash() -> None:
    raise RuntimeError("Deliberate worker failure")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("mode", [WorkerMode.PROCESS, WorkerMode.THREAD])
def test_crash_stops_only_its_owner(mode: WorkerMode) -> None:
    application = multiprocessing.Value("b", False)
    owner = multiprocessing.Value("b", False)
    independent = multiprocessing.Value("b", False)
    registry = WorkerRegistry(global_kill_flag=application, worker_mode=mode)
    sibling = registry.create_worker(
        target=_wait_for_stop,
        name="sibling",
        shutdown_flag=owner,
        kwargs={"stop": owner},
    )
    unrelated = registry.create_worker(
        target=_wait_for_stop,
        name="unrelated",
        shutdown_flag=independent,
        kwargs={"stop": independent},
    )
    failing = registry.create_worker(target=_crash, name="failing", shutdown_flag=owner)
    registry.start_heartbeat()
    try:
        for worker in (sibling, unrelated, failing):
            worker.start()
        deadline = time.monotonic() + 20
        while (
            failing.is_alive() or sibling.is_alive()
        ) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(1.5)
        assert failing.exitcode not in (None, 0)
        assert not sibling.is_alive()
        assert owner.value
        assert not application.value
        assert unrelated.is_alive()
    finally:
        independent.value = True
        registry.shutdown_all()
