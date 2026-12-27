"""PyTorch Geometric import shim for PyTorch builds without legacy torch.jit.script."""

from __future__ import annotations

import torch

if not hasattr(torch.jit, "script"):
    def _eager_script_noop(obj=None, *args, **kwargs):
        if obj is None:
            return lambda fn: fn
        return obj

    torch.jit.script = _eager_script_noop  # type: ignore[attr-defined]
