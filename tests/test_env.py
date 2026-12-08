"""Unit tests for the PyTorch BackCom-NOMA STAR-RIS environment (Eqs. 1-8, 10-13)."""
from __future__ import annotations

import math

import pytest
import torch

from aoi.baselines import aligned_phases, best_beta, policy_exhaustive, policy_random
from aoi.env import BackComEnv, Params


@pytest.mark.parametrize("K,N", [(3, 16), (4, 32)])
def test_faithful_mdp_dimensions(K: int, N: int):
    p = Params(K=K, N=N, mdp_mode="faithful")
    env = BackComEnv(E=8, params=p, seed=0, device="cpu")
    s = env.observe()
    assert s.shape == (8, 27 * K), f"Expected 27K={27*K}, got {s.shape}"
    assert env.s_dim == 27 * K
    k = torch.zeros(8, dtype=torch.long)
    beta = torch.full((8, 2), 0.5)
    oL = env.llc_obs(k, beta)
    assert oL.shape == (8, 25 * K + 4 * N), f"Expected 25K+4N={25*K+4*N}, got {oL.shape}"
    assert env.l_dim == 25 * K + 4 * N


def test_phase_alignment_achieves_upper_bound():
    p = Params(K=3, N=16)
    env = BackComEnv(E=16, params=p, seed=7, device="cpu")
    k = torch.full((16,), 1, dtype=torch.long)
    beta = torch.full((16, 2), 0.5)
    th_opt = aligned_phases(env, k)
    out = env.outcome(k, beta, th_opt)
    upper = env.aligned_gain()[torch.arange(16), :, k]
    assert torch.allclose(out["hbar_pow"], upper, rtol=1e-4, atol=1e-12)

    # Random phases should achieve ~1/N of aligned gain on transmission link
    gains = []
    for _ in range(200):
        th_rnd = torch.rand((16, 2, p.N)) * (2.0 * math.pi)
        gains.append(env.outcome(k, beta, th_rnd)["hbar_pow"][:, 1].mean().item())
    ratio = upper[:, 1].mean().item() / (sum(gains) / len(gains))
    assert p.N / 2.0 < ratio < 2.0 * p.N


def test_aoi_battery_and_energy_harvesting_invariants():
    p = Params(K=3, N=16)
    env = BackComEnv(E=16, params=p, seed=11, device="cpu")
    for _ in range(150):
        a_before = env.A.clone()
        k, beta, theta = policy_random(env)
        s_next, r, info = env.step(k, beta, theta)

        # Eq. (7): AoI resets to 1 or increments by 1 capped at A_max
        valid_aoi = (env.A == 1.0) | (env.A == (a_before + 1.0).clamp(max=p.A_max))
        assert valid_aoi.all()

        # Eq. (6): Battery bounded in [0, B_max]
        assert (env.B >= 0.0).all()
        assert (env.B <= env.Bmax + 1e-12).all()

        # Finiteness
        assert torch.isfinite(s_next).all()
        assert torch.isfinite(r).all()
        assert (info["align"] >= 0.0).all() and (info["align"] <= 1.0 + 1e-5).all()


def test_exhaustive_beats_random():
    p = Params(K=3, N=16)
    env_ex = BackComEnv(E=32, params=p, seed=42, device="cpu")
    env_rn = BackComEnv(E=32, params=p, seed=42, device="cpu")
    a_ex, a_rn = [], []
    for _ in range(60):
        _, _, i1 = env_ex.step(*policy_exhaustive(env_ex))
        _, _, i2 = env_rn.step(*policy_random(env_rn))
        a_ex.append(i1["A_mean"].mean().item())
        a_rn.append(i2["A_mean"].mean().item())
    assert sum(a_ex) / len(a_ex) < sum(a_rn) / len(a_rn)
