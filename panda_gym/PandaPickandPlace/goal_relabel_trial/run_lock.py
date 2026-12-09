"""Use an operating-system lock so only one trainer writes a run directory."""

import errno
import os
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def run_lock(directory, *, fresh=False):
    directory = Path(directory)
    lock_path = directory / ".training.lock"
    # Keep the file across runs. Its open handle owns the lock, so the OS also
    # releases it if the trainer is killed. Unlinking it would race a new writer.
    with lock_path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError(f"Another trainer is writing to {directory}.") from exc
        if fresh and any(entry != lock_path for entry in directory.iterdir()):
            raise FileExistsError(f"Use a new or empty output directory, or resume the existing run in {directory}.")
        yield
