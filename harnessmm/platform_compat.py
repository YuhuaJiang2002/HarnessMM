"""Advisory file locks on POSIX and Windows.

POSIX uses ``fcntl.flock``. Windows has no ``fcntl``; ``msvcrt.locking`` provides
an exclusive byte-range lock on the first byte of the file, which is enough for
the lease-file use in this repository.
"""

from __future__ import annotations

try:  # POSIX
    import fcntl as _fcntl
except ImportError:  # Windows
    _fcntl = None

if _fcntl is not None:
    LOCK_EX = _fcntl.LOCK_EX
    LOCK_UN = _fcntl.LOCK_UN
    LOCK_NB = _fcntl.LOCK_NB
    LOCK_SH = getattr(_fcntl, "LOCK_SH", LOCK_EX)

    def flock(fd: int, operation: int) -> None:
        _fcntl.flock(fd, operation)

else:
    import msvcrt
    import os

    LOCK_EX = 1
    LOCK_UN = 2
    LOCK_NB = 4
    LOCK_SH = LOCK_EX

    def flock(fd: int, operation: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        if operation & LOCK_UN:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return
        mode = msvcrt.LK_NBLCK if operation & LOCK_NB else msvcrt.LK_LOCK
        msvcrt.locking(fd, mode, 1)
