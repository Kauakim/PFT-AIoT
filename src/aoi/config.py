"""Configuration loader: reads `.env` (if present) and the process environment.
Process environment variables take precedence over `.env`.
"""
from __future__ import annotations

import os
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = v.split("#")[0].strip().strip('"').strip("'")
    return vals


_DOTENV = _load_dotenv(ROOT / ".env")


def get(name: str, default: Any, cast: type | None = None) -> Any:
    raw = os.environ.get(name, _DOTENV.get(name))
    if raw is None or raw == "":
        return default
    cast = cast or type(default)
    if cast is bool:
        return str(raw).lower() in ("1", "true", "yes", "on")
    return cast(raw)


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve execution device ('auto' prefers CUDA when available)."""
    req = (requested or get("DEVICE", "auto", str)).lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def results_dir() -> Path:
    d = ROOT / get("RESULTS_DIR", "results", str)
    for sub in ("runs", "metrics", "figures"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def run_dir(name: str) -> Path:
    d = results_dir() / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_params(**overrides: Any):
    """Build `Params` applying `PARAM_<FIELD>` from env/.env and explicit overrides."""
    from .env import Params

    p = Params()
    upd: dict[str, Any] = {}
    for f in fields(Params):
        key = "PARAM_" + f.name.upper()
        if os.environ.get(key, _DOTENV.get(key)) not in (None, ""):
            upd[f.name] = get(key, getattr(p, f.name))
    mdp_mode = os.environ.get("MDP_MODE", _DOTENV.get("MDP_MODE"))
    if mdp_mode and "mdp_mode" not in upd:
        upd["mdp_mode"] = mdp_mode
    upd.update(overrides)
    return replace(p, **upd)
