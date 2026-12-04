"""Minimal POSIX-compatible advisory locks for Windows-only script imports."""

from __future__ import annotations

import os
import sys

try:
    import msvcrt
except ImportError as exc:  # pragma: no cover - imported only on Windows
    raise RuntimeError("This compatibility module is only for Windows") from exc


LOCK_EX = 0x1
LOCK_SH = 0x2
LOCK_NB = 0x4
LOCK_UN = 0x8


def _fd(target: int | object) -> int:
    return target if isinstance(target, int) else target.fileno()


def flock(target: int | object, operation: int) -> None:
    descriptor = _fd(target)
    os.lseek(descriptor, 0, os.SEEK_SET)
    if operation & LOCK_UN:
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        return
    if operation & LOCK_EX:
        mode = msvcrt.LK_NBLCK if operation & LOCK_NB else msvcrt.LK_LOCK
    elif operation & LOCK_SH:
        mode = msvcrt.LK_NBRLCK if operation & LOCK_NB else msvcrt.LK_RLCK
    else:
        raise ValueError("flock requires LOCK_EX, LOCK_SH, or LOCK_UN")
    msvcrt.locking(descriptor, mode, 1)


fcntl = sys.modules[__name__]
