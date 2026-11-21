"""Model-based benchmarks: Random, Exhaustive (discretised candidate evaluation)
and the phase / reflection-coefficient search used inside PPO-AO."""
import itertools
import numpy as np


def aligned_phases(env, k):
    """Closed-form element-wise phase alignment for the selected pair:
    reflection path co-phased with the direct link, transmission path co-phased
    across elements (STAR-RIS element-wise CSI, as assumed for PPO-AO)."""
    idx = np.arange(env.E)
    th_r = np.angle(env.hrb[idx, k])[:, None] - np.angle(env.casc[idx, 0, k])
    th_t = -np.angle(env.casc[idx, 1, k])
    return np.stack([th_r, th_t], 1)                        # (E,2,N)


def beta_grid(p):
    return np.linspace(p.beta_min, p.beta_max, p.n_beta)


def _gain(env, o, k):
    A = env.A[np.arange(env.E), :, k]                       # (E,2)
    return (o['psi'] * (A - 1)).sum(1) + 1e-3 * o['Eh'].sum((1, 2))


def best_beta(env, k):
    """Search the n_beta x n_beta reflection-coefficient grid for pair k
    (phases aligned in closed form).  Returns beta (E,2), theta (E,2,N), score (E,)."""
    p = env.p
    th = aligned_phases(env, k)
    grid = beta_grid(p)
    best = np.full(env.E, -np.inf); bb = np.zeros((env.E, 2))
    for br, bt in itertools.product(grid, grid):
        beta = np.tile([br, bt], (env.E, 1))
        sc = _gain(env, env.outcome(k, beta, th), k)
        m = sc > best
        best = np.where(m, sc, best); bb[m] = beta[m]
    return bb, th, best


def policy_random(env, rng):
    p = env.p
    k = rng.integers(0, p.K, env.E)
    beta = rng.uniform(p.beta_min, p.beta_max, (env.E, 2))
    theta = rng.uniform(0, 2 * np.pi, (env.E, 2, p.N))
    return k, beta, theta


def policy_exhaustive(env, rng=None):
    best = np.full(env.E, -np.inf)
    kk = np.zeros(env.E, int); bb = np.zeros((env.E, 2)); th = np.zeros((env.E, 2, env.p.N))
    for k in range(env.p.K):
        kv = np.full(env.E, k)
        b, t, sc = best_beta(env, kv)
        m = sc > best
        best = np.where(m, sc, best); kk[m] = k; bb[m] = b[m]; th[m] = t[m]
    return kk, bb, th


def rollout(env, policy, T=None, rng=None):
    """Run `policy(env, rng)->(k,beta,theta)` for T slots; return metrics (means over envs/time)."""
    rng = rng or np.random.default_rng(1)
    T = T or env.p.T
    env.reset()
    A, Az, Eh, out, suc = [], [], [], [], []
    for _ in range(T):
        k, beta, theta = policy(env, rng)
        _, r, info = env.step(k, beta, theta)
        A.append(info['A_mean']); Az.append(info['A_zone']); Eh.append(info['Eh'])
        out.append(info['outage']); suc.append(info['succ'])
    return dict(AoI=np.mean(A), AoI_zone=np.mean(Az, 0).mean(0), EH=np.mean(Eh),
                outage=np.mean(out), succ=np.mean(suc))
