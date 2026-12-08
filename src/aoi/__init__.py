"""STAR-RIS-assisted BackCom-NOMA AoI minimization framework (PyTorch GPU-accelerated)."""

from .config import get, make_params, resolve_device, results_dir, run_dir
from .env import BackComEnv, Params

__all__ = [
    "BackComEnv",
    "Params",
    "get",
    "make_params",
    "resolve_device",
    "results_dir",
    "run_dir",
]
