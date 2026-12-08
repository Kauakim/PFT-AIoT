"""
Base class for all PyTorch HDRL agents with:
  - Unified training loop (progress logging, CSV + NPZ metrics history, config/summary JSON)
  - Full disk checkpointing (`checkpoint_best.pt` on every new best + periodic `checkpoint_last.pt`)
  - Exact `--resume` support restoring weights, optimizers, iteration counter, and history
  - Early-stopping guard (divergence, non-finite values, plateau) with automatic best-weight restore
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..checkpoint import save_checkpoint
from ..env import BackComEnv


@dataclass
class StopConfig:
    """Early-stopping / best-checkpoint guard measured on smoothed training AoI."""
    window: int = 15
    warmup: int = 40
    div_tol: float = 0.18
    div_patience: int = 40
    plateau_patience: int = 180
    min_delta: float = 0.01
    enabled: bool = True


class BaseHDRLAgent(ABC):
    """Abstract base for HDRL agents (PPO, A2C, PPO-AO, SAC, TD3)."""

    algo: str = "base"
    mode: str = "hdrl"

    def __init__(self, env: BackComEnv, seed: int = 0) -> None:
        self.env = env
        self.p = env.p
        self.device = env.device
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    # ---- interface to be implemented by subclasses ----------------------------
    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable hyperparameters needed to reconstruct this agent."""

    @abstractmethod
    def model_state_dict(self) -> dict[str, Any]:
        """Return state_dicts of all networks / trainable parameters."""

    @abstractmethod
    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        """Load state_dicts of all networks / trainable parameters."""

    @abstractmethod
    def optim_state_dict(self) -> dict[str, Any]:
        """Return state_dicts of all optimizers."""

    @abstractmethod
    def load_optim_state_dict(self, state: dict[str, Any]) -> None:
        """Load state_dicts of all optimizers."""

    @abstractmethod
    def act_exec(
        self, s: torch.Tensor, deterministic: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast inference returning `(k, beta, theta)` tensors on `self.device`."""

    @abstractmethod
    def train_iteration(self, it: int, total_iters: int, lr_final_frac: float) -> dict[str, float]:
        """Run one training iteration and return a flat dict of scalar metrics (must include 'aoi')."""

    def is_finite(self) -> bool:
        for st in self.model_state_dict().values():
            if isinstance(st, dict):
                for v in st.values():
                    if isinstance(v, torch.Tensor) and not torch.isfinite(v).all():
                        return False
            elif isinstance(st, torch.Tensor) and not torch.isfinite(st).all():
                return False
        return True

    def _clone_model_state(self) -> dict[str, Any]:
        """Fast on-device tensor clone without Python deepcopy overhead."""
        out: dict[str, Any] = {}
        for k, st in self.model_state_dict().items():
            if isinstance(st, dict):
                out[k] = {sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)) for sk, sv in st.items()}
            elif isinstance(st, torch.Tensor):
                out[k] = st.detach().clone()
            else:
                out[k] = copy.deepcopy(st)
        return out

    def policy(
        self, deterministic: bool = True
    ) -> Callable[[BackComEnv], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return a callable `policy(env) -> (k, beta, theta)` for `baselines.rollout`."""

        @torch.no_grad()
        def _fn(env: BackComEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            prev_env = self.env
            self.env = env
            try:
                return self.act_exec(env.observe(), deterministic=deterministic)
            finally:
                self.env = prev_env

        return _fn

    # ---- unified training loop with full checkpointing ------------------------
    def train(
        self,
        iters: int,
        run_dir: Path | str | None = None,
        log_every: int = 20,
        save_every: int = 50,
        stop: StopConfig | None = None,
        lr_final_frac: float = 0.25,
        resume_state: dict[str, Any] | None = None,
        log_fn: Callable[[str], None] = print,
    ) -> dict[str, Any]:
        """Train for `iters` total iterations, saving complete artifacts under `run_dir`."""
        stop = stop or StopConfig(enabled=False)
        out_dir = Path(run_dir) if run_dir is not None else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg_payload = {
                "algo": self.algo,
                "mode": self.mode,
                "device": str(self.device),
                "iters": int(iters),
                "lr_final_frac": float(lr_final_frac),
                "stop": asdict(stop),
                "agent_config": self.get_config(),
                "params": self.p.to_dict(),
            }
            (out_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

        # Initialize or restore training progress
        start_iter = 0
        best = float("inf")
        best_it = -1
        best_snap: dict[str, Any] | None = None
        best_dirty = False
        bad = 0
        elapsed_prev = 0.0
        history: dict[str, list[float]] = {}

        if resume_state:
            start_iter = int(resume_state.get("iter", -1)) + 1
            best = float(resume_state.get("best_smooth", float("inf")))
            best_it = int(resume_state.get("best_iter", -1))
            bad = int(resume_state.get("bad_count", 0))
            elapsed_prev = float(resume_state.get("wall_time_s", 0.0))
            if out_dir is not None and (out_dir / "history.npz").exists():
                npz = np.load(out_dir / "history.npz")
                history = {k: npz[k].tolist() for k in npz.files}
            if out_dir is not None and (out_dir / "checkpoint_best.pt").exists():
                best_ckpt = torch.load(out_dir / "checkpoint_best.pt", map_location=self.device, weights_only=False)
                best_snap = best_ckpt["model_state"]
            log_fn(f"[resume] continuing from iter {start_iter}/{iters} (best={best:.3f}@{best_it})")

        csv_file = None
        csv_writer = None
        csv_fields: list[str] = []
        reason = "completed"
        t0 = time.perf_counter()

        try:
            for it in range(start_iter, iters):
                metrics = self.train_iteration(it, iters, lr_final_frac)
                aoi = float(metrics["aoi"])

                # Append to history dict
                history.setdefault("iter", []).append(float(it))
                for k, v in metrics.items():
                    history.setdefault(k, []).append(float(v))

                aoi_hist = history["aoi"]
                sm = float(np.mean(aoi_hist[-stop.window :]))
                history.setdefault("aoi_smooth", []).append(sm)

                is_periodic_save = save_every > 0 and ((it + 1) % save_every == 0)
                is_log_step = bool(log_every) and (it % log_every == 0 or it == iters - 1)

                # Write CSV row incrementally (flush only on log/save steps to avoid disk I/O stalls)
                if out_dir is not None:
                    row = {"iter": it, "aoi_smooth": sm, **metrics}
                    if csv_writer is None:
                        csv_fields = list(row.keys())
                        mode = "a" if (resume_state and (out_dir / "metrics.csv").exists()) else "w"
                        csv_file = open(out_dir / "metrics.csv", mode, newline="", encoding="utf-8")
                        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
                        if mode == "w":
                            csv_writer.writeheader()
                    csv_writer.writerow({k: row.get(k, "") for k in csv_fields})
                    if is_log_step or is_periodic_save:
                        csv_file.flush()

                # Check finiteness
                if not (math.isfinite(aoi) and self.is_finite()):
                    reason = f"non-finite values at iteration {it}"
                    break

                # Best snapshot tracking purely in memory (zero per-iteration disk I/O)
                if len(aoi_hist) >= stop.window and sm < best - stop.min_delta:
                    best = sm
                    best_it = it
                    best_snap = self._clone_model_state()
                    best_dirty = True
                    bad = 0
                elif best_snap is not None and sm > best * (1.0 + stop.div_tol):
                    bad += 1
                else:
                    bad = 0

                wall = elapsed_prev + (time.perf_counter() - t0)

                # Periodic disk checkpointing every `save_every` (`CHECKPOINT_EVERY`) iterations
                if out_dir is not None and is_periodic_save:
                    t_state = {
                        "iter": it,
                        "best_iter": best_it,
                        "best_smooth": best,
                        "bad_count": bad,
                        "wall_time_s": wall,
                        "reason": "running",
                    }
                    save_checkpoint(out_dir / "checkpoint_last.pt", self, t_state, include_optimizers=True)
                    if best_dirty and best_snap is not None:
                        save_checkpoint(
                            out_dir / "checkpoint_best.pt",
                            self,
                            t_state,
                            include_optimizers=False,
                            model_state_override=best_snap,
                        )
                        best_dirty = False
                    np.savez_compressed(
                        out_dir / "history.npz",
                        **{k: np.asarray(v, dtype=np.float32) for k, v in history.items()},
                    )

                if is_log_step:
                    aoi_r = metrics.get("aoi_r", float("nan"))
                    aoi_t = metrics.get("aoi_t", float("nan"))
                    outage = metrics.get("outage", float("nan"))
                    align = metrics.get("align", float("nan"))
                    rew = metrics.get("reward", float("nan"))
                    log_fn(
                        f"  it {it:4d}/{iters} | AoI {aoi:6.3f} (r {aoi_r:5.2f}, t {aoi_t:5.2f}) "
                        f"| smooth {sm:6.3f} | best {best:6.3f}@{best_it:4d} "
                        f"| out {outage*100:4.1f}% | al {align:4.2f} | rew {rew:7.4f} | {wall:5.1f}s"
                    )

                # Early stopping rules
                if stop.enabled and it >= stop.warmup:
                    if bad >= stop.div_patience:
                        reason = (
                            f"unstable: smoothed AoI {sm:.2f} > {best * (1 + stop.div_tol):.2f} "
                            f"for {bad} iterations"
                        )
                        break
                    if stop.plateau_patience > 0 and best_snap is not None and (it - best_it) >= stop.plateau_patience:
                        reason = f"plateau: no improvement for {it - best_it} iterations"
                        break
        finally:
            if csv_file is not None:
                csv_file.close()

        wall_total = elapsed_prev + (time.perf_counter() - t0)
        last_iter = int(history["iter"][-1]) if "iter" in history and history["iter"] else -1

        if best_snap is None:
            best_it = last_iter
            best = float(history["aoi_smooth"][-1]) if "aoi_smooth" in history else float("inf")

        final_state = {
            "iter": last_iter,
            "best_iter": best_it,
            "best_smooth": best,
            "bad_count": bad,
            "wall_time_s": wall_total,
            "reason": reason,
        }

        # Save final checkpoint before restoring best weights (so --resume continues cleanly)
        if out_dir is not None:
            save_checkpoint(out_dir / "checkpoint_last.pt", self, final_state, include_optimizers=True)

        # Restore best weights into the agent and write checkpoint_best.pt once at exit
        if best_snap is not None:
            self.load_model_state_dict(best_snap)
        if out_dir is not None:
            save_checkpoint(out_dir / "checkpoint_best.pt", self, final_state, include_optimizers=False)

        if out_dir is not None:
            np.savez_compressed(
                out_dir / "history.npz",
                **{k: np.asarray(v, dtype=np.float32) for k, v in history.items()},
            )
            summary = {
                "algo": self.algo,
                "mode": self.mode,
                "device": str(self.device),
                **final_state,
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "history": {k: np.asarray(v, dtype=np.float32) for k, v in history.items()},
            "hist": np.asarray(history.get("aoi", []), dtype=np.float32),
            "smooth": np.asarray(history.get("aoi_smooth", []), dtype=np.float32),
            "best_iter": best_it,
            "best_smooth": best,
            "last_iter": last_iter,
            "wall_time_s": wall_total,
            "reason": reason,
        }
