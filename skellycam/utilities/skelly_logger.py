import logging
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:

    class SkellyLogger(logging.Logger):
        def loop(self, msg: object, *args: object, **kwargs: object) -> None: ...
        def trace(self, msg: object, *args: object, **kwargs: object) -> None: ...
        def api(self, msg: object, *args: object, **kwargs: object) -> None: ...
        def success(self, msg: object, *args: object, **kwargs: object) -> None: ...
else:
    SkellyLogger = logging.Logger


def get_logger(name: str) -> SkellyLogger:
    return cast("SkellyLogger", logging.getLogger(name))
