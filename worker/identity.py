import os
import socket
from functools import cache


@cache
def worker_id() -> str:
    """Host and pid, recorded on every claim.

    Not used for correctness (the claim token does that), but it is what turns
    "this job has been processing for ten minutes" into a process you can go and
    look at.
    """
    return f"{socket.gethostname()}:{os.getpid()}"
