"""Advisory whole-file locks that behave the same on Linux servers and a local Windows GPU."""

import time

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt


def flock(handle, *, shared=False, blocking=True):
    """Lock an open file until it is closed; raise BlockingIOError when non-blocking and held.

    Windows has no shared mode here, so a shared request takes the exclusive lock: it still
    fails while another process holds the file, which is what every caller checks for.
    """
    if fcntl is not None:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(handle, mode if blocking else mode | fcntl.LOCK_NB)
        return
    handle.seek(0)
    while True:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as error:
            if not blocking:
                raise BlockingIOError(*error.args) from error
        time.sleep(0.5)
