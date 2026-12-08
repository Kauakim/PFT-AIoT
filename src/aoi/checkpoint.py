"""
Complete structured PyTorch checkpointing (.pt) for all HDRL agents.

Every saved checkpoint contains:
  - schema version & agent identifier (algo, mode)
  - full physical environment Params (dict)
  - full agent hyperparameters (dict)
  - network state_dicts (all actors, critics, target nets, log_alpha)
  - optimizer state_dicts (enabling exact `--resume`)
  - training state (iter, best_iter, best_smooth, bad_count, wall_time_s, reason)
  - RNG states (PyTorch CPU + CUDA if available)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .env import BackComEnv, Params

CHECKPOINT_VERSION = "2.0"


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any] | None, device: torch.device) -> None:
    if not state:
        return
    if "cpu" in state:
        torch.set_rng_state(state["cpu"].cpu())
    if "cuda" in state and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def save_checkpoint(
    path: Path | str,
    agent: Any,
    training_state: dict[str, Any],
    include_optimizers: bool = True,
    model_state_override: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a complete `.pt` checkpoint to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": CHECKPOINT_VERSION,
        "algo": agent.algo,
        "mode": agent.mode,
        "params": agent.p.to_dict(),
        "agent_config": agent.get_config(),
        "model_state": model_state_override if model_state_override is not None else agent.model_state_dict(),
        "optim_state": agent.optim_state_dict() if include_optimizers else None,
        "training_state": dict(training_state),
        "rng_state": _capture_rng_state(agent.device),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(
    path: Path | str,
    env: BackComEnv | None = None,
    device: torch.device | str | None = None,
    load_optimizers: bool = False,
    restore_rng: bool = False,
) -> tuple[Any, Params, dict[str, Any]]:
    """Reconstruct an agent from a `.pt` checkpoint.

    Returns `(agent, params, training_state)`.
    """
    from .agents import create_agent

    path = Path(path)
    dev = (
        torch.device(device)
        if device is not None
        else (env.device if env is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    )
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    params = Params.from_dict(ckpt["params"])
    if env is None:
        env = BackComEnv(E=1, params=params, seed=0, device=dev)

    cfg = dict(ckpt["agent_config"])
    algo = ckpt["algo"]
    agent = create_agent(algo=algo, env=env, **cfg)
    agent.load_model_state_dict(ckpt["model_state"])
    if load_optimizers and ckpt.get("optim_state") is not None:
        agent.load_optim_state_dict(ckpt["optim_state"])
    if restore_rng:
        _restore_rng_state(ckpt.get("rng_state"), dev)
    return agent, params, dict(ckpt.get("training_state", {}))
