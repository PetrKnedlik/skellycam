import sys
import time
from dataclasses import dataclass
from skellycam.core.camera.camera_worker import CameraWorker, CameraState
from skellycam.core.camera.config.camera_config import CameraConfig, CameraConfigs
from skellycam.core.camera_group.camera_group_ipc import CameraGroupIPC
from skellycam.core.camera_group.camera_orchestrator import CameraOrchestrator
from skellycam.core.camera_group.camera_status import CameraStatus
from skellycam.core.ipc.process_management.worker_registry import WorkerRegistry
from skellycam.core.ipc.pubsub.pubsub_manager import TopicTypes
from skellycam.core.types.type_overloads import CameraIdString
from skellycam.utilities.skelly_logger import get_logger

logger = get_logger(__name__)


@dataclass
class CameraManager:
    ipc: CameraGroupIPC
    orchestrator: CameraOrchestrator
    camera_workers: dict[CameraIdString, CameraWorker]

    @property
    def all_ready(self) -> bool:
        return self.orchestrator.all_ready

    @property
    def unique_workers(self) -> list[CameraWorker]:
        return list(
            {id(worker): worker for worker in self.camera_workers.values()}.values()
        )

    @classmethod
    def create(
        cls,
        *,
        ipc: CameraGroupIPC,
        worker_registry: WorkerRegistry,
        camera_configs: CameraConfigs,
    ) -> "CameraManager":
        logger.info(
            f"Starting camera manager process with {len(camera_configs)} cameras"
        )

        camera_statuses: dict[CameraIdString, CameraStatus] = {
            camera_id: CameraStatus() for camera_id in camera_configs.keys()
        }
        orchestrator = CameraOrchestrator.from_statuses(camera_statuses=camera_statuses)

        # Both lenses of a stereo camera share one device index, so they share one worker
        configs_by_index: dict[int, list[CameraConfig]] = {}
        for camera_config in camera_configs.values():
            configs_by_index.setdefault(camera_config.camera_index, []).append(
                camera_config
            )

        camera_workers: dict[CameraIdString, CameraWorker] = {}
        for configs in configs_by_index.values():
            camera_worker = CameraWorker.create(
                ipc=ipc,
                worker_registry=worker_registry,
                orchestrator=orchestrator,
                configs=configs,
                update_camera_settings_subscription=ipc.pubsub.topics[
                    TopicTypes.UPDATE_CAMERA_SETTINGS
                ].get_subscription(),
                shm_subscription=ipc.pubsub.topics[
                    TopicTypes.SHM_UPDATES
                ].get_subscription(),
                recording_info_subscription=ipc.pubsub.topics[
                    TopicTypes.RECORDING_INFO
                ].get_subscription(),
            )
            for camera_config in configs:
                camera_workers[camera_config.camera_id] = camera_worker

        return cls(
            ipc=ipc,
            camera_workers=camera_workers,
            orchestrator=orchestrator,
        )

    def start(self) -> None:
        logger.info("Starting camera processes...")
        # On Windows, multiprocessing.spawn causes each child process to
        # re-import the full module tree. Spawning many children simultaneously
        # creates a file-locking race (PermissionError) because Windows holds
        # brief exclusive locks during file reads, and antivirus real-time
        # scanning amplifies the contention. Staggering spawns lets each child
        # finish its import phase before the next one starts.
        _SPAWN_STAGGER_SECONDS: float = 0.25 if sys.platform == "win32" else 0.0

        for worker in self.unique_workers:
            if _SPAWN_STAGGER_SECONDS >= 0:
                time.sleep(_SPAWN_STAGGER_SECONDS)
            worker.start()

    async def pause_unpause(self, await_state: bool = True) -> None:
        if self.orchestrator.any_cameras_paused:
            await self.unpause(await_unpaused=await_state)
        else:
            await self.pause(await_paused=await_state)

    async def pause(self, await_paused: bool) -> None:
        await self.orchestrator.pause(await_paused=await_paused)

    async def unpause(self, await_unpaused: bool) -> None:
        await self.orchestrator.unpause(await_unpaused=await_unpaused)

    def close(self) -> None:
        logger.info("Closing camera manager and all camera processes...")
        self.ipc.should_continue = False
        self.orchestrator.close()

        # Mark all workers as intentionally terminated before shutdown
        # so the child monitor doesn't trigger a cascade kill
        camera_workers = self.unique_workers
        for camera_worker in camera_workers:
            camera_worker.worker._intentionally_terminated = True

        # Phase 1: Wait for all processes to exit on their own (parallel)
        for camera_worker in camera_workers:
            camera_worker.worker.join(timeout=3.0)

        # Phase 2: SIGTERM any stragglers (parallel)
        still_alive = [w for w in camera_workers if w.worker.is_alive()]
        if still_alive:
            logger.warning(
                f"{len(still_alive)} camera process(es) didn't exit in time, sending SIGTERM"
            )
            for camera_worker in still_alive:
                camera_worker.worker.terminate()
            for camera_worker in still_alive:
                camera_worker.worker.join(timeout=3.0)

        # Phase 3: SIGKILL any remaining (parallel)
        still_alive = [w for w in camera_workers if w.worker.is_alive()]
        if still_alive:
            logger.error(
                f"{len(still_alive)} camera process(es) didn't respond to SIGTERM, sending SIGKILL"
            )
            for camera_worker in still_alive:
                camera_worker.worker.kill()
            for camera_worker in still_alive:
                camera_worker.worker.join(timeout=2.0)

        zombies = [w for w in camera_workers if w.worker.is_alive()]
        if zombies:
            raise RuntimeError(
                f"{len(zombies)} camera process(es) could not be killed: "
                f"{[w.camera_ids for w in zombies]}"
            )

        self.camera_workers.clear()
        logger.success("Camera manager closed all camera processes successfully.")

    def to_state(self) -> dict[CameraIdString, CameraState]:
        return {
            camera_id: self.camera_workers[camera_id].to_state(camera_id)
            for camera_id in self.camera_workers
        }
