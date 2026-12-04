"""Non-authoritative process timing fallback for Windows import compatibility."""

from __future__ import annotations

from types import SimpleNamespace
import sys
import time


RUSAGE_SELF = 0
RUSAGE_CHILDREN = 1


def getrusage(who: int) -> SimpleNamespace:
    user_time = time.process_time() if who == RUSAGE_SELF else 0.0
    return SimpleNamespace(ru_utime=user_time, ru_stime=0.0)


resource = sys.modules[__name__]
