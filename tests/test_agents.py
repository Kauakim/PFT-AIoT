"""Smoke tests for all 5 HDRL agents (PPO, A2C, PPO-AO, SAC, TD3), MAC count, periodic Q-critic, and checkpoint save/resume."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from aoi.agents import SUPPORTED_ALGOS, StopConfig, create_agent
from aoi.agents.off_policy import PHASE_SCALE, PeriodicPhaseTwinQCritic
from aoi.checkpoint import load_checkpoint
from aoi.env import BackComEnv, Params


def test_paper_exact_mac_count_for_ppo_and_sac():
    """Paper Section III-B:
      - PPO/A2C/TD3 actors: n_h*(55K + 6N) + 2*n_h^2 = 197,888 MACs at K=3, N=16, n_h=256
      - SAC actors (mean + log_std heads): n_h*(58K + 8N) + 2*n_h^2 = 208,384 MACs
    """
    p = Params(K=3, N=16, mdp_mode="faithful")
    env = BackComEnv(E=2, params=p, seed=0, device="cpu")

    def linear_macs(mod: torch.nn.Module) -> int:
        return sum(m.in_features * m.out_features for m in mod.modules() if isinstance(m, torch.nn.Linear))

    ag_ppo = create_agent("ppo", env, hidden=256, seed=0)
    assert linear_macs(ag_ppo.piH) + linear_macs(ag_ppo.piL) == 197_888

    ag_td3 = create_agent("td3", env, hidden=256, seed=0)
    assert linear_macs(ag_td3.piH) + linear_macs(ag_td3.piL) == 197_888

    ag_sac = create_agent("sac", env, hidden=256, seed=0)
    expected_sac = 256 * (58 * 3 + 8 * 16) + 2 * (256 ** 2)
    assert linear_macs(ag_sac.piH) + linear_macs(ag_sac.piL) == expected_sac


def test_periodic_phase_q_critic_continuity_across_branch_cut():
    """Verify Q_L(o_L, -pi) == Q_L(o_L, +pi) identically on the unit circle."""
    q = PeriodicPhaseTwinQCritic(cue_dim=73, act_dim=32, hidden=64)
    oL = torch.randn(4, 139)
    a_minus_pi = torch.full((4, 32), -math.pi / PHASE_SCALE)
    a_plus_pi = torch.full((4, 32), +math.pi / PHASE_SCALE)
    q1_m, q2_m = q(oL, a_minus_pi)
    q1_p, q2_p = q(oL, a_plus_pi)
    assert torch.allclose(q1_m, q1_p, atol=1e-5)
    assert torch.allclose(q2_m, q2_p, atol=1e-5)


def test_pc_range_randomization():
    p = Params(K=3, N=16, pc_range=(0.10, 0.26))
    env = BackComEnv(E=32, params=p, seed=5, device="cpu")
    assert env.Pc_vec.shape == (32,)
    assert float(env.Pc_vec.min()) >= 0.10 and float(env.Pc_vec.max()) <= 0.26
    assert float(env.Pc_vec.std()) > 0.01


@pytest.mark.parametrize("algo", SUPPORTED_ALGOS)
def test_agent_train_checkpoint_and_resume(algo: str, tmp_path: Path):
    p = Params(K=3, N=16, T=12, mdp_mode="faithful")
    env = BackComEnv(E=8, params=p, seed=0, device="cpu")

    kwargs = {"hidden": 64, "seed": 1}
    if algo in ("sac", "td3"):
        kwargs.update({"batch_size": 16, "buffer_size": 2000, "warmup_steps": 16, "updates_per_iter": 2})
    else:
        kwargs.update({"minibatch": 32, "epochs": 2})

    ag = create_agent(algo, env, **kwargs)
    rdir = tmp_path / f"run_{algo}"
    res1 = ag.train(iters=3, run_dir=rdir, log_every=0, save_every=2, stop=StopConfig(enabled=False))

    assert (rdir / "checkpoint_best.pt").exists()
    assert (rdir / "checkpoint_last.pt").exists()
    assert (rdir / "config.json").exists()
    assert (rdir / "summary.json").exists()
    assert (rdir / "metrics.csv").exists()
    assert (rdir / "history.npz").exists()
    assert res1["last_iter"] == 2

    # Load best checkpoint for deterministic inference
    ag_eval, p_loaded, _ = load_checkpoint(rdir / "checkpoint_best.pt", device="cpu")
    assert p_loaded.K == p.K and p_loaded.N == p.N
    k, beta, theta = ag_eval.policy(deterministic=True)(env)
    assert k.shape == (8,) and beta.shape == (8, 2) and theta.shape == (8, 2, p.N)

    # Resume training from checkpoint_last.pt for 2 more iterations
    ag_res, _, rstate = load_checkpoint(rdir / "checkpoint_last.pt", env=env, device="cpu", load_optimizers=True)
    res2 = ag_res.train(
        iters=5, run_dir=rdir, log_every=0, save_every=2, stop=StopConfig(enabled=False), resume_state=rstate
    )
    assert res2["last_iter"] == 4
    assert len(res2["hist"]) == 5


def test_td3_noise_decay_and_update_counter_persistence(tmp_path: Path):
    p = Params(K=3, N=16, T=10, mdp_mode="faithful")
    env = BackComEnv(E=8, params=p, seed=0, device="cpu")
    ag = create_agent(
        "td3", env, hidden=64, seed=1,
        batch_size=16, buffer_size=1000, warmup_steps=16, updates_per_iter=3,
        expl_noise=0.25, expl_noise_final=0.05,
    )
    rdir = tmp_path / "td3_persist"
    ag.train(iters=3, run_dir=rdir, log_every=0, save_every=0, stop=StopConfig(enabled=False))
    assert math.isclose(ag._cur_expl_noise, 0.05, abs_tol=1e-6)
    assert ag._upd_count == 9
    ag2, _, _ = load_checkpoint(rdir / "checkpoint_last.pt", env=env, device="cpu", load_optimizers=True)
    assert ag2._upd_count == 9
    assert math.isclose(ag2._cur_expl_noise, 0.05, abs_tol=1e-6)
