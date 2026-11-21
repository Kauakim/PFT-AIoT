"""
STAR-RIS-assisted BackCom-NOMA environment (replication of Haider et al.,
"Age of Information Minimization in STAR-RIS-Assisted BackCom-NOMA Networks",
IEEE WCL 2026).

Equation numbers in comments refer to the paper.  The paper does NOT publish
geometry, path-loss constants, noise, packet size, bandwidth, energy costs,
slot length, episode length or PPO hyper-parameters.  Every such value is
marked "ASSUMED" in `Params` and was chosen only so that the qualitative
operating point of the paper is reproduced (AoI ~5-9, ~60 % active outage,
EH ~1e-5 J/slot).  Vectorised over E independent environments.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Params:
    # ---- given in the paper ------------------------------------------------
    K: int = 3                     # BSN pairs
    N: int = 16                    # STAR-RIS elements
    zeta_r: float = 0.45           # energy splitting (reflection)
    zeta_t: float = 0.55           # energy splitting (transmission)
    beta_min: float = 0.25
    beta_max: float = 0.80
    delta_frac: float = 0.72       # delta_0 = 0.72 tau
    Bmax_r: float = 1.75e-3        # J   (smallest value of the Bmax sweep)
    Bmax_t: float = 1.60e-3        # J
    n_beta: int = 5                # reflection-coefficient grid (PPO-AO / Exhaustive)
    # ---- ASSUMED (not in the paper) ----------------------------------------
    Pc: float = 0.20               # W   CE transmit power (Fig. 4 sweeps 0.1..0.26)
    tau: float = 1.0               # s   slot length
    bandwidth: float = 1e5         # Hz
    noise_dbm_hz: float = -174.0
    noise_figure_db: float = 6.0
    L_bits: float = 4.5e5          # packet size
    eta: float = 0.5               # EH efficiency
    A_max: float = 20.0
    pl0_db: float = -30.0          # path loss at 1 m
    pl0_f_db: float = -20.0        # CE->BSN (CE assumed directional, +10 dB)
    alpha_f: float = 2.2           # CE -> BSN
    alpha_g: float = 2.2           # BSN -> STAR-RIS
    alpha_h: float = 2.2           # STAR-RIS -> BR
    alpha_d: float = 3.2           # direct r_k -> BR
    rician_k_db: float = 3.0       # K-factor of STAR-RIS related links
    d_r: float = 4.0               # reflection-zone distance to STAR-RIS (m)
    d_t: float = 5.5               # transmission-zone distance to STAR-RIS (m)
    d_br: float = 8.0              # STAR-RIS -> BR (m)
    y_spacing: float = 2.0         # lateral spacing between pairs (m)
    ce_pos: tuple = (2.0, 6.0)     # CE position (m); STAR-RIS at origin
    E_sen: float = 4.0e-5          # J   sensing/processing energy
    P_cir: float = 2.0e-5          # W   circuit power during backscatter
    E_sw: float = 5.0e-6           # J   switching overhead
    B0_frac: float = 0.05          # initial battery / Bmax
    T: int = 100                   # slots per episode
    # reward weights (paper does not give them)
    wA: float = 1.0
    wS: float = 0.6
    wO: float = 0.4
    wF: float = 0.2
    wH: float = 0.5                # effective-channel term of U_S (alignment quality)

    @property
    def sigma2(self):
        return 10 ** ((self.noise_dbm_hz + 10 * np.log10(self.bandwidth)
                       + self.noise_figure_db - 30) / 10)

    @property
    def delta0(self):
        return self.delta_frac * self.tau

    @property
    def E_act(self):               # E^c_{u_k}: active-mode consumption
        return self.E_sen + self.P_cir * self.delta0 + self.E_sw


def _pl(d, alpha, pl0_db):
    return 10 ** (pl0_db / 10) * d ** (-alpha)


class BackComEnv:
    def __init__(self, E=1, params=None, seed=0):
        self.p = params or Params()
        self.E = E
        self.rng = np.random.default_rng(seed)
        p = self.p
        K, N = p.K, p.N
        # ---- geometry (STAR-RIS at origin, reflection side x>0, BR at (d_br,0)) ----
        y = (np.arange(K) - (K - 1) / 2) * p.y_spacing
        pos_r = np.stack([np.full(K, p.d_r), y], 1)
        pos_t = np.stack([np.full(K, -p.d_t), y], 1)
        self.pos = np.stack([pos_r, pos_t], 0)                      # (2,K,2)
        ce = np.array(p.ce_pos)
        d_f = np.linalg.norm(self.pos - ce, axis=-1)                # (2,K)
        d_g = np.linalg.norm(self.pos, axis=-1)
        d_d = np.linalg.norm(pos_r - np.array([p.d_br, 0.0]), axis=-1)
        self.pl_f = _pl(d_f, p.alpha_f, p.pl0_f_db)
        self.pl_g = _pl(d_g, p.alpha_g, p.pl0_db)
        self.pl_h = _pl(p.d_br, p.alpha_h, p.pl0_db)
        self.pl_d = _pl(d_d, p.alpha_d, p.pl0_db)
        # ---- LoS steering vectors (ULA, half-wavelength) ----
        n = np.arange(N)
        ang_g = np.arctan2(self.pos[..., 1], self.pos[..., 0])      # (2,K)
        self.a_g = np.exp(1j * np.pi * n[None, None, :] * np.sin(ang_g)[..., None])
        self.a_h = np.exp(1j * np.pi * n * np.sin(0.0))             # BR on broadside
        self.Kric = 10 ** (p.rician_k_db / 10)
        self.Bmax = np.array([p.Bmax_r, p.Bmax_t])[None, :, None]   # (1,2,1)
        self.zeta = np.array([p.zeta_r, p.zeta_t])
        self.reset()

    # ------------------------------------------------------------------ channel
    def _cn(self, *shape):
        return (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape)) / np.sqrt(2)

    def _draw_channels(self):
        p, E, K, N = self.p, self.E, self.p.K, self.p.N
        kr = self.Kric
        los, nl = np.sqrt(kr / (kr + 1)), np.sqrt(1 / (kr + 1))
        # f: CE -> BSN (Rician, scalar)
        self.f = np.sqrt(self.pl_f)[None] * (los + nl * self._cn(E, 2, K))
        # g: BSN -> STAR-RIS (Rician, N)
        self.g = np.sqrt(self.pl_g)[None, ..., None] * (
            los * self.a_g[None] + nl * self._cn(E, 2, K, N))
        # h_sb: STAR-RIS -> BR (Rician, N)
        self.hsb = np.sqrt(self.pl_h) * (los * self.a_h[None] + nl * self._cn(E, N))
        # direct r_k -> BR (Rayleigh)
        self.hrb = np.sqrt(self.pl_d)[None] * self._cn(E, K)
        # cascade phases and aligned gains used as features
        self.casc = np.conj(self.hsb)[:, None, None, :] * self.g    # (E,2,K,N)

    # -------------------------------------------------------------------- reset
    def reset(self):
        p, E, K = self.p, self.E, self.p.K
        self.A = np.ones((E, 2, K))
        self.B = np.broadcast_to(p.B0_frac * self.Bmax, (E, 2, K)).copy()
        self.last = np.zeros((E, K))
        self.starv = np.zeros((E, K))
        self.t = 0
        self._draw_channels()
        return self.observe()

    # ------------------------------------------------------------- observations
    def aligned_gain(self):
        """|h_bar|^2 with perfect phase alignment (upper bound), shape (E,2,K)."""
        mag = np.abs(self.casc).sum(-1) * np.sqrt(self.zeta)[None, :, None]
        direct = np.zeros_like(mag)
        direct[:, 0] = np.abs(self.hrb)
        return (mag + direct) ** 2

    def observe(self):
        p = self.p
        lf = np.log10(np.abs(self.f) ** 2 + 1e-30)
        lh = np.log10(self.aligned_gain() + 1e-30)
        s = np.concatenate([
            ((self.A - 1) / (p.A_max - 1)).reshape(self.E, -1),
            (self.B / self.Bmax).reshape(self.E, -1),
            ((lf + 4.0) / 2).reshape(self.E, -1),
            ((lh + 8.0) / 2).reshape(self.E, -1),
            self.last, np.minimum(self.starv, 10) / 10], 1)
        return s

    def llc_obs(self, k, beta):
        """Compressed LLC observation O_L(s, a_H): element-wise cascade phases of
        the selected pair (relative to the direct-link phase) + scalar context."""
        idx = np.arange(self.E)
        c_r = self.casc[idx, 0, k]                      # (E,N)
        c_t = self.casc[idx, 1, k]
        ph_r, ph_t = np.angle(c_r), np.angle(c_t)
        ph_d = np.angle(self.hrb[idx, k])[:, None]
        mr = np.log10(np.abs(c_r) + 1e-30); mt = np.log10(np.abs(c_t) + 1e-30)
        ctx = np.concatenate([ph_d, np.cos(ph_d), np.sin(ph_d), beta,
                              np.log10(np.abs(self.hrb[idx, k])[:, None] + 1e-30) / 4 + 1], 1)
        return np.concatenate([ph_r, ph_t, (mr + 6) / 2, (mt + 6) / 2, ctx], 1)

    @property
    def s_dim(self): return 10 * self.p.K

    @property
    def l_dim(self): return 4 * self.p.N + 6

    # ------------------------------------------------------------------ physics
    def outcome(self, k, beta, theta):
        """Evaluate one slot for the dominant pair k (E,), reflection coefficients
        beta (E,2) in [beta_min,beta_max] and phases theta (E,2,N).  Pure function
        of the current state (does not modify it).  Implements Eqs. (1)-(6)."""
        p, E, K = self.p, self.E, self.p.K
        idx = np.arange(E)
        sq = np.sqrt(self.zeta)
        # (1) effective backward channel of the selected pair
        cas = self.casc[idx, :, k]                                  # (E,2,N)
        hbar = (cas * np.exp(1j * theta)).sum(-1) * sq[None]        # (E,2)
        hbar[:, 0] += self.hrb[idx, k]
        f = self.f[idx, :, k]                                       # (E,2)
        # activation: phi = chi * 1{B >= E^c}
        Bsel = self.B[idx, :, k]
        phi = (Bsel >= p.E_act).astype(float)                       # (E,2)
        # (3) received backscatter power
        Gam = phi * p.Pc * beta * np.abs(f) ** 2 * np.abs(hbar) ** 2
        # NOMA/SIC: strongest-received-power-first
        r_first = Gam[:, 0] >= Gam[:, 1]
        G_s = np.where(r_first, Gam[:, 0], Gam[:, 1]); G_w = np.where(r_first, Gam[:, 1], Gam[:, 0])
        gam_s = G_s / (G_w + p.sigma2); gam_w = G_w / p.sigma2
        gam = np.stack([np.where(r_first, gam_s, gam_w), np.where(r_first, gam_w, gam_s)], 1)
        # (4) delivered bits and packet success
        D = phi * p.delta0 * p.bandwidth * np.log2(1 + gam)
        psi = (D >= p.L_bits) & (phi > 0)
        # (5) harvested energy for every BSN (selected ones lose beta*delta0 of harvesting time)
        Eh = p.eta * p.Pc * np.abs(self.f) ** 2 * p.tau            # (E,2,K)
        chi = np.zeros((E, K)); chi[idx, k] = 1
        Eh_sel = p.eta * p.Pc * np.abs(f) ** 2 * (p.tau - beta * p.delta0)
        Eh[idx, :, k] = Eh_sel
        return dict(hbar=hbar, phi=phi, Gam=Gam, gam=gam, D=D, psi=psi, Eh=Eh, chi=chi)

    def step(self, k, beta, theta):
        """Advance one slot.  Returns (obs, reward, info)."""
        p, E, K = self.p, self.E, self.p.K
        idx = np.arange(E)
        o = self.outcome(k, beta, theta)
        phi, psi, Eh = o['phi'], o['psi'], o['Eh']
        # (6) battery update, discarded energy
        used = np.zeros((E, 2, K)); used[idx, :, k] = phi * p.E_act
        newB_raw = self.B - used + Eh
        newB = np.minimum(self.Bmax, newB_raw)
        overflow = np.maximum(newB_raw - self.Bmax, 0).sum((1, 2))
        outage = (1 - phi).sum(1)                                   # energy outage of the selected pair
        # (7) AoI update with generate-at-will packets
        psi_full = np.zeros((E, 2, K), bool); psi_full[idx, :, k] = psi
        A_old = self.A
        A_new = np.where(psi_full, 1.0, np.minimum(A_old + 1, p.A_max))
        # service history
        served = psi_full.any(1).astype(float)
        self.starv = np.where(served > 0, 0, self.starv + 1)
        self.last = np.zeros((E, K)); self.last[idx, k] = 1
        # reward (13) in compact form
        C_A = A_new.sum((1, 2)) / (2 * K * p.A_max)
        U_S = (A_old - A_new).clip(min=0).sum((1, 2)) / (2 * K * p.A_max) + 0.5 * psi.sum(1) / 2
        C_O = outage / 2
        zone_gap = np.abs(A_new[:, 0].mean(1) - A_new[:, 1].mean(1)) / p.A_max
        C_F = zone_gap + 0.1 * self.starv.max(1) / 10
        # effective-channel term of U_S: |h_bar|^2 relative to its perfectly aligned upper bound
        al = self.aligned_gain()[idx, :, k]
        U_H = (np.abs(o['hbar']) ** 2 / (al + 1e-30)).clip(0, 1).mean(1)
        r = -p.wA * C_A + p.wS * U_S + p.wH * U_H - p.wO * C_O - p.wF * C_F
        self.A, self.B = A_new, newB
        self.t += 1
        self._draw_channels()
        info = dict(A_mean=A_new.mean((1, 2)), A_zone=A_new.mean(2), Eh=Eh.mean((1, 2)),
                    outage=outage / 2, succ=psi.sum(1) / 2, overflow=overflow)
        return self.observe(), r, info
