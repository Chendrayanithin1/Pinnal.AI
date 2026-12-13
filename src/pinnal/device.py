"""The one place that chooses where Warp kernels run.

Warp's CPU backend runs the same kernels as CUDA and keeps autodiff, so there is no
separate NumPy solver. Override with the PINNAL_DEVICE environment variable
("cpu" or "cuda:0").
"""

from __future__ import annotations

import os

import warp as wp

_initialised = False


def init() -> None:
    global _initialised
    if not _initialised:
        wp.config.quiet = True
        wp.init()
        _initialised = True


def get_device() -> str:
    init()
    wanted = os.environ.get("PINNAL_DEVICE")
    if wanted:
        return wanted
    return "cuda:0" if wp.is_cuda_available() else "cpu"
