"""Process-level serialization for local Gurobi operations."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class SerialResourceBusyError(RuntimeError):
    """Raised when another process already owns the local Gurobi lock."""


_THREAD_LOCK = threading.Lock()


def default_gurobi_lock_path() -> Path:
    """Return the project-local lock path used by all Gurobi entry points."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "results" / ".gurobi_serial.lock"


@contextmanager
def gurobi_serial_lock(path: str | Path | None = None) -> Iterator[Path]:
    """Hold an exclusive process and thread lock for one Gurobi operation."""
    lock_path = Path(path) if path is not None else default_gurobi_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not _THREAD_LOCK.acquire(blocking=False):
        raise SerialResourceBusyError("local Gurobi serial lock is already held in this process")

    handle = None
    acquired = False
    try:
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise SerialResourceBusyError(
                    f"local Gurobi serial lock is busy: {lock_path}"
                ) from exc
            acquired = True
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise SerialResourceBusyError(
                    f"local Gurobi serial lock is busy: {lock_path}"
                ) from exc
            acquired = True
        yield lock_path
    finally:
        if handle is not None:
            if acquired:
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            handle.close()
        _THREAD_LOCK.release()
