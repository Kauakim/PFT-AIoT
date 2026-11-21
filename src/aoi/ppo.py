"""Minimal PPO / A2C in pure NumPy (PyTorch is not required).

Hierarchical policy: HLC pi_H(a_H|s) and LLC pi_L(a_L|o_L).
* sep_adv=False : joint ratio of the factorised policy, one shared advantage.
* sep_adv=True  : independent ratios per level; the LLC uses its own short-horizon
                  critic/advantage (its action only affects the current slot).
Training has an early-stopping guard (see `StopConfig`): it keeps a snapshot of the
best smoothed-AoI iteration, stops when training becomes unstable (divergence,
NaN, or no recovery) and restores the best weights.
"""
from dataclasses import dataclass
import numpy as np
from .baselines import best_beta


class MLP:
    def __init__(self, sizes, rng, out_scale=0.01):
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            sc = out_scale if i == len(sizes) - 2 else np.sqrt(2)
            M = rng.standard_normal((a, b)); q, _ = np.linalg.qr(M if a >= b else M.T)
            W = (q if a >= b else q.T)[:a, :b] * sc
            self.W.append(W.astype(np.float64)); self.b.append(np.zeros(b))
        self.m = [np.zeros_like(x) for x in self.W + self.b]
        self.v = [np.zeros_like(x) for x in self.W + self.b]
        self.t = 0

    def forward(self, x):
        self.cache = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self.cache.append(x)
        return x

    def backward(self, gout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        g = gout
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (1 - self.cache[i + 1] ** 2)
            gW[i] = self.cache[i].T @ g; gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW + gb

    def adam(self, grads, lr, clip=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        sc = min(1.0, clip / (gn + 1e-8))
        self.t += 1
        for i, (p, g) in enumerate(zip(self.W + self.b, grads)):
            g = g * sc
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t); vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

    def state(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def load(self, st):
        for w, s in zip(self.W, st[0]): w[...] = s
        for b, s in zip(self.b, st[1]): b[...] = s

    def finite(self):
        return all(np.isfinite(x).all() for x in self.W + self.b)


class Gauss:
    """Diagonal Gaussian head with state-independent log-std."""
    def __init__(self, dim, log_std0, ls_min=-2.5):
        self.ls = np.full(dim, log_std0); self.m = np.zeros(dim); self.v = np.zeros(dim); self.t = 0
        self.ls_min = ls_min

    def logp(self, a, mu):
        sd = np.exp(self.ls)
        return (-0.5 * ((a - mu) / sd) ** 2 - self.ls - 0.9189385).sum(1)

    def adam(self, g, lr):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        self.ls -= lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        np.clip(self.ls, self.ls_min, 0.5, out=self.ls)


@dataclass
class StopConfig:
    """Early-stopping / best-checkpoint guard (all measured on the smoothed training AoI)."""
    window: int = 20            # moving-average window (iterations)
    warmup: int = 40            # no stopping decision before this iteration
    div_tol: float = 0.15       # unstable if smoothed AoI > best * (1 + div_tol) ...
    div_patience: int = 40      # ... for this many consecutive iterations
    plateau_patience: int = 400 # stop if no new best for this many iterations (0 = off)
    min_delta: float = 0.01     # an improvement must beat the best by this much
    enabled: bool = True


class Agent:
    """mode: 'hdrl' -> HLC (pair, beta) + LLC (STAR-RIS phases)           [proposed]
             'ao'   -> HLC picks the pair only; beta / phases by model-based search (PPO-AO)
       algo: 'ppo' or 'a2c' (a2c = one epoch, no clipping)"""
    def __init__(self, env, mode='hdrl', algo='ppo', nh=256, seed=0, lr=3e-4, lr_L=None,
                 gamma=0.95, lam=0.95, epochs=4, mb=512, clip=0.2, ent=1e-3,
                 sep_adv=False, gamma_L=0.6, ls0_H=-0.5, ls0_L=-1.0, ls_min=-2.5):
        self.env, self.mode, self.algo = env, mode, algo
        self.p = env.p; K, N = self.p.K, self.p.N
        rng = np.random.default_rng(seed); self.rng = rng
        self.hdim = 3 * K if mode == 'hdrl' else K
        self.piH = MLP([env.s_dim, nh, nh, self.hdim], rng); self.gH = Gauss(self.hdim, ls0_H, ls_min)
        self.V = MLP([env.s_dim, nh, nh, 1], rng, out_scale=1.0)
        self.sep_adv = sep_adv and mode == 'hdrl'
        if mode == 'hdrl':
            self.piL = MLP([env.l_dim, nh, nh, 2 * N], rng); self.gL = Gauss(2 * N, ls0_L, ls_min)
            if self.sep_adv:
                self.VL = MLP([env.s_dim + env.l_dim, nh, nh, 1], rng, out_scale=1.0)
        self.lr0, self.lr, self.lr_L0 = lr, lr, lr_L or lr
        self.lr_L = self.lr_L0
        self.gamma, self.lam, self.gamma_L = gamma, lam, gamma_L
        self.epochs = 1 if algo == 'a2c' else epochs
        self.mb, self.clip, self.ent = mb, (None if algo == 'a2c' else clip), ent

    # ----------------------------------------------------------- snapshots
    def _nets(self):
        n = {'piH': self.piH, 'V': self.V}
        if self.mode == 'hdrl':
            n['piL'] = self.piL
            if self.sep_adv: n['VL'] = self.VL
        return n

    def snapshot(self):
        d = {k: n.state() for k, n in self._nets().items()}
        d['gH'] = self.gH.ls.copy()
        if self.mode == 'hdrl': d['gL'] = self.gL.ls.copy()
        return d

    def restore(self, d):
        for k, n in self._nets().items(): n.load(d[k])
        self.gH.ls[...] = d['gH']
        if self.mode == 'hdrl': self.gL.ls[...] = d['gL']

    def finite(self):
        return all(n.finite() for n in self._nets().values())

    # -- action decoding ----------------------------------------------------
    def decode(self, aH, aL=None):
        p, K = self.p, self.p.K
        k = np.argmax(aH[:, :K], 1)
        sig = 1 / (1 + np.exp(-aH[:, K:]))
        b = p.beta_min + (p.beta_max - p.beta_min) * sig
        idx = np.arange(len(k))
        beta = np.stack([b[idx, k], b[idx, K + k]], 1)
        theta = np.mod(aL, 2 * np.pi).reshape(len(k), 2, p.N)
        return k, beta, theta

    def act(self, s, deterministic=False):
        env = self.env
        muH = self.piH.forward(s)
        aH = muH if deterministic else muH + np.exp(self.gH.ls) * self.rng.standard_normal(muH.shape)
        out = dict(aH=aH, lpH=self.gH.logp(aH, muH))
        if self.mode == 'hdrl':
            K = self.p.K
            k = np.argmax(aH[:, :K], 1)
            sig = 1 / (1 + np.exp(-aH[:, K:])); b = self.p.beta_min + (self.p.beta_max - self.p.beta_min) * sig
            idx = np.arange(len(k)); beta = np.stack([b[idx, k], b[idx, K + k]], 1)
            oL = env.llc_obs(k, beta)
            muL = self.piL.forward(oL)
            aL = muL if deterministic else muL + np.exp(self.gL.ls) * self.rng.standard_normal(muL.shape)
            out.update(oL=oL, aL=aL, lpL=self.gL.logp(aL, muL))
            k, beta, theta = self.decode(aH, aL)
        else:
            k = np.argmax(aH[:, :self.p.K], 1)
            beta, theta, _ = best_beta(env, k)
            out['lpL'] = np.zeros(len(k))
        out['exec'] = (k, beta, theta)
        return out

    # -- data collection -------------------------------------------------------
    @staticmethod
    def _gae(r, v, last_v, gamma, lam):
        T = len(r); adv = np.zeros_like(r); g = 0
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else v[t + 1]
            g = r[t] + gamma * nv - v[t] + gamma * lam * g; adv[t] = g
        return adv, adv + v

    def collect(self, T):
        env = self.env
        s = env.reset(); buf = {k: [] for k in ['s', 'aH', 'oL', 'aL', 'lpH', 'lpL', 'r', 'v', 'vL']}
        AoI = []
        for _ in range(T):
            o = self.act(s)
            buf['v'].append(self.V.forward(s)[:, 0])
            if self.sep_adv: buf['vL'].append(self.VL.forward(np.concatenate([s, o['oL']], 1))[:, 0])
            s2, r, info = env.step(*o['exec'])
            buf['s'].append(s); buf['aH'].append(o['aH']); buf['lpH'].append(o['lpH']); buf['lpL'].append(o['lpL'])
            buf['r'].append(r)
            if self.mode == 'hdrl': buf['oL'].append(o['oL']); buf['aL'].append(o['aL'])
            AoI.append(info['A_mean']); s = s2
        r, v = np.array(buf['r']), np.array(buf['v'])
        advH, retH = self._gae(r, v, self.V.forward(s)[:, 0], self.gamma, self.lam)
        flat = lambda x: np.concatenate(x, 0)
        d = dict(s=flat(buf['s']), aH=flat(buf['aH']), lpH=np.concatenate(buf['lpH']), lpL=np.concatenate(buf['lpL']),
                 advH=advH.reshape(-1), retH=retH.reshape(-1))
        if self.mode == 'hdrl':
            d.update(oL=flat(buf['oL']), aL=flat(buf['aL']))
            if self.sep_adv:
                vL = np.array(buf['vL'])
                # bootstrap value of the LLC at the terminal state: reuse the last LLC prediction
                advL, retL = self._gae(r, vL, vL[-1], self.gamma_L, self.lam)
                d.update(advL=advL.reshape(-1), retL=retL.reshape(-1))
        return d, float(np.mean(AoI)), float(r.mean())

    # -- update ------------------------------------------------------------------
    def _coef(self, ratio, A):
        if self.clip is None:
            return -A
        act = ((A > 0) & (ratio < 1 + self.clip)) | ((A < 0) & (ratio > 1 - self.clip))
        return np.where(act, -A * ratio, 0.0)

    def update(self, d):
        n = len(d['advH']); nrm = lambda a: (a - a.mean()) / (a.std() + 1e-8)
        aH_, aL_ = nrm(d['advH']), (nrm(d['advL']) if self.sep_adv else None)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.mb):
                j = perm[i:i + self.mb]; B = len(j)
                muH = self.piH.forward(d['s'][j]); sdH = np.exp(self.gH.ls)
                lpH = self.gH.logp(d['aH'][j], muH)
                if self.mode == 'hdrl':
                    muL = self.piL.forward(d['oL'][j]); sdL = np.exp(self.gL.ls)
                    lpL = self.gL.logp(d['aL'][j], muL)
                if self.sep_adv:
                    cH = self._coef(np.exp(np.clip(lpH - d['lpH'][j], -10, 10)), aH_[j])[:, None] / B
                    cL = self._coef(np.exp(np.clip(lpL - d['lpL'][j], -10, 10)), aL_[j])[:, None] / B
                else:
                    tot, old = lpH, d['lpH'][j]
                    if self.mode == 'hdrl': tot, old = lpH + lpL, d['lpH'][j] + d['lpL'][j]
                    cH = self._coef(np.exp(np.clip(tot - old, -10, 10)), aH_[j])[:, None] / B
                    cL = cH
                zH = (d['aH'][j] - muH) / sdH
                self.piH.adam(self.piH.backward(cH * zH / sdH), self.lr)
                self.gH.adam((cH * (zH ** 2 - 1)).sum(0) - self.ent, self.lr)
                if self.mode == 'hdrl':
                    zL = (d['aL'][j] - muL) / sdL
                    self.piL.adam(self.piL.backward(cL * zL / sdL), self.lr_L)
                    self.gL.adam((cL * (zL ** 2 - 1)).sum(0) - self.ent, self.lr_L)
                v = self.V.forward(d['s'][j])[:, 0]
                self.V.adam(self.V.backward(((v - d['retH'][j]) / B)[:, None]), self.lr)
                if self.sep_adv:
                    xv = np.concatenate([d['s'][j], d['oL'][j]], 1)
                    vl = self.VL.forward(xv)[:, 0]
                    self.VL.adam(self.VL.backward(((vl - d['retL'][j]) / B)[:, None]), self.lr)

    # -- training loop with early stopping ----------------------------------------
    def train(self, iters, T=None, log=None, stop=None, lr_final_frac=1.0, log_fn=print):
        """Returns dict(hist, best_iter, best_smooth, stopped, reason).  On exit the
        weights of the best (smoothed-AoI) iteration are restored."""
        T = T or self.p.T; stop = stop or StopConfig(enabled=False)
        hist, smooth = [], []
        best, best_it, best_snap, bad, reason = np.inf, -1, None, 0, 'completed'
        for it in range(iters):
            frac = 1 - (1 - lr_final_frac) * it / max(iters - 1, 1)     # linear lr decay
            self.lr, self.lr_L = self.lr0 * frac, self.lr_L0 * frac
            data, aoi, rew = self.collect(T)
            self.update(data); hist.append(aoi)
            sm = float(np.mean(hist[-stop.window:])); smooth.append(sm)
            if log and it % log == 0:
                log_fn(f'  it {it:5d}  AoI {aoi:7.3f}  smooth {sm:7.3f}  best {best:7.3f}@{best_it}  reward {rew:8.4f}')
            if not (np.isfinite(aoi) and self.finite()):
                reason = f'non-finite values at iteration {it}'; break
            if it >= stop.window and sm < best - stop.min_delta:
                best, best_it, best_snap, bad = sm, it, self.snapshot(), 0
            elif best_snap is not None and sm > best * (1 + stop.div_tol):
                bad += 1
            else:
                bad = 0
            if stop.enabled and it >= stop.warmup:
                if bad >= stop.div_patience:
                    reason = f'unstable: smoothed AoI {sm:.2f} > {best * (1 + stop.div_tol):.2f} for {bad} iterations'; break
                if stop.plateau_patience and best_snap is not None and it - best_it >= stop.plateau_patience:
                    reason = f'plateau: no improvement for {it - best_it} iterations'; break
        if best_snap is not None:
            self.restore(best_snap)
        return dict(hist=np.array(hist), smooth=np.array(smooth), best_iter=best_it,
                    best_smooth=best, last_iter=len(hist) - 1, reason=reason)

    def policy(self, deterministic=True):
        def f(env, rng):
            self.env = env
            return self.act(env.observe(), deterministic)['exec']
        return f
