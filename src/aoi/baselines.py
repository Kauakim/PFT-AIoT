"""
GPU-vectorized model-based benchmarks and evaluation utilities in PyTorch:
- Closed-form element-wise STAR-RIS phase alignment (used by PPO-AO & Exhaustive)
- Vectorized 5x5 reflection-coefficient grid search (best_beta)
- Exhaustive search (energy-aware candidate evaluation so Exhaustive <= PPO-AO <= HDRL-PPO)
- Random policy
- Fast batched rollout evaluator
"""
from __future__ import annotations

from typing import Callable

import torch

from .env import BackComEnv, Params


def aligned_phases(env: BackComEnv, k: torch.Tensor) -> torch.Tensor:
    """Closed-form element-wise phase alignment for selected pair k (E,):
    - reflection path co-phased with direct link h_rb
    - transmission path co-phased across all N elements
    Returns theta of shape (E, 2, N) in [0, 2*pi).
    """
    idx = env._e_idx
    th_r = torch.angle(env.hrb[idx, k]).unsqueeze(1) - torch.angle(env.casc[idx, 0, k])
    th_t = -torch.angle(env.casc[idx, 1, k])
    return torch.remainder(torch.stack([th_r, th_t], dim=1), 2.0 * torch.pi)


def beta_grid_pairs(p: Params, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return all n_beta^2 pairs (beta_r, beta_t) of shape (G, 2), where G = n_beta^2."""
    g = torch.linspace(p.beta_min, p.beta_max, p.n_beta, device=device, dtype=dtype)
    br, bt = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([br.reshape(-1), bt.reshape(-1)], dim=1)  # (G, 2)


def _jit_score_candidates(
    hbar_pow: torch.Tensor,
    f_pow_k: torch.Tensor,
    B_sel: torch.Tensor,
    A_sel: torch.Tensor,
    beta_grid: torch.Tensor,
    Pc_bcast: torch.Tensor,
    E_act: float,
    sigma2: float,
    delta0: float,
    bandwidth: float,
    L_bits: float,
    eta: float,
    tau: float,
) -> torch.Tensor:
    phi = (B_sel >= E_act).to(B_sel.dtype)
    phi_g = phi.unsqueeze(-2)
    if phi.ndim == 2:
        beta_g = beta_grid.unsqueeze(0)
    else:
        beta_g = beta_grid.view(1, 1, beta_grid.shape[0], 2)
    base_pow = (phi * Pc_bcast * f_pow_k * hbar_pow).unsqueeze(-2)
    Gam = base_pow * beta_g

    r_first = Gam[..., 0] >= Gam[..., 1]
    G_s = torch.where(r_first, Gam[..., 0], Gam[..., 1])
    G_w = torch.where(r_first, Gam[..., 1], Gam[..., 0])
    gam_s = G_s / (G_w + sigma2)
    gam_w = G_w / sigma2
    gam = torch.stack(
        [torch.where(r_first, gam_s, gam_w), torch.where(r_first, gam_w, gam_s)],
        dim=-1,
    )

    D = phi_g * delta0 * bandwidth * torch.log2(1.0 + gam)
    psi = ((D >= L_bits) & (phi_g > 0.0)).to(B_sel.dtype)

    Eh_sel = eta * Pc_bcast.unsqueeze(-2) * f_pow_k.unsqueeze(-2) * (tau - beta_g * delta0)
    zone_w = torch.tensor([1.0, 1.15], device=B_sel.device, dtype=B_sel.dtype)

    aoi_gain = (psi * (A_sel.unsqueeze(-2) - 1.0) * zone_w).sum(dim=-1)
    wasted_tx = (phi_g * (1.0 - psi)).sum(dim=-1) * 1.5
    outage_pen = (1.0 - phi_g).sum(dim=-1) * 0.25
    eh_bonus = (Eh_sel / (E_act + 1e-30)).sum(dim=-1) * 0.35
    return aoi_gain - wasted_tx - outage_pen + eh_bonus


@torch.no_grad()
def _score_from_aligned(
    env: BackComEnv,
    hbar_pow: torch.Tensor,
    f_pow_k: torch.Tensor,
    B_sel: torch.Tensor,
    A_sel: torch.Tensor,
    beta_grid: torch.Tensor,
) -> torch.Tensor:
    p = env.p
    pc_b = env.Pc_vec.unsqueeze(1) if B_sel.ndim == 2 else env.Pc_vec.view(-1, 1, 1)
    return _jit_score_candidates(
        hbar_pow, f_pow_k, B_sel, A_sel, beta_grid, pc_b,
        p.E_act, p.sigma2, p.delta0, p.bandwidth, p.L_bits, p.eta, p.tau,
    )


@torch.no_grad()
def best_beta(env: BackComEnv, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 5x5 reflection-coefficient search for pair k (E,) with closed-form phases.
    Returns (beta (E, 2), theta (E, 2, N), best_score (E,)).
    """
    idx = env._e_idx
    grid = beta_grid_pairs(env.p, env.device, env.dtype)
    scores = _score_from_aligned(
        env,
        env.aligned_gain()[idx, :, k],
        env.f_pow[idx, :, k],
        env.B[idx, :, k],
        env.A[idx, :, k],
        grid,
    )  # (E, G)
    best_sc, best_idx = scores.max(dim=1)
    th = aligned_phases(env, k)
    return grid[best_idx], th, best_sc


@torch.no_grad()
def policy_random(env: BackComEnv, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random baseline policy."""
    p = env.p
    dev = env.device
    g = gen or env.gen
    k = torch.randint(0, p.K, (env.E,), generator=g, device=dev, dtype=torch.long)
    beta = p.beta_min + (p.beta_max - p.beta_min) * torch.rand(
        (env.E, 2), generator=g, device=dev, dtype=env.dtype
    )
    theta = (2.0 * torch.pi) * torch.rand((env.E, 2, p.N), generator=g, device=dev, dtype=env.dtype)
    return k, beta, theta


@torch.no_grad()
def policy_exhaustive(env: BackComEnv, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully vectorized discretized exhaustive-search benchmark over all K x n_beta^2
    candidates simultaneously, with closed-form element-wise phase alignment."""
    E, K = env.E, env.p.K
    grid = beta_grid_pairs(env.p, env.device, env.dtype)  # (G, 2)
    G = grid.shape[0]
    # Permute (E, 2, K) -> (E, K, 2) and evaluate all K*G candidates in a single pass
    scores = _score_from_aligned(
        env,
        env.aligned_gain().permute(0, 2, 1),
        env.f_pow.permute(0, 2, 1),
        env.B.permute(0, 2, 1),
        env.A.permute(0, 2, 1),
        grid,
    )  # (E, K, G)
    flat_idx = scores.reshape(E, K * G).argmax(dim=1)
    best_k = flat_idx // G
    best_g = flat_idx % G
    best_b = grid[best_g]
    best_th = aligned_phases(env, best_k)
    return best_k, best_b, best_th


@torch.no_grad()
def rollout(
    env: BackComEnv,
    policy: Callable[[BackComEnv], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    T: int | None = None,
) -> dict[str, float | list[float]]:
    """Run `policy(env) -> (k, beta, theta)` for T slots; return averaged metrics.
    Accumulates metrics on-device to avoid per-slot CUDA stream synchronizations.
    """
    T = T or env.p.T
    env.reset()
    z = lambda: torch.zeros((), device=env.device, dtype=env.dtype)
    sums = {
        "A_mean": z(),
        "A_r": z(),
        "A_t": z(),
        "Eh": z(),
        "outage": z(),
        "succ": z(),
        "overflow": z(),
        "align": z(),
        "reward": z(),
    }
    for _ in range(T):
        k, beta, theta = policy(env)
        _, r, info = env.step(k, beta, theta)
        sums["A_mean"] += info["A_mean"].mean()
        sums["A_r"] += info["A_r"].mean()
        sums["A_t"] += info["A_t"].mean()
        sums["Eh"] += info["Eh"].mean()
        sums["outage"] += info["outage"].mean()
        sums["succ"] += info["succ"].mean()
        sums["overflow"] += info["overflow"].sum()
        sums["align"] += info["align"].mean()
        sums["reward"] += r.mean()

    vals = {k: float(v.item()) for k, v in sums.items()}
    return {
        "AoI": vals["A_mean"] / T,
        "AoI_zone": [vals["A_r"] / T, vals["A_t"] / T],
        "EH": vals["Eh"] / T,
        "outage": vals["outage"] / T,
        "succ": vals["succ"] / T,
        "overflow_total": vals["overflow"],
        "align": vals["align"] / T,
        "reward": vals["reward"] / T,
    }
