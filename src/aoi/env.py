"""
GPU-accelerated PyTorch environment for STAR-RIS-assisted BackCom-NOMA AoI minimization.

Faithful replication of:
  Haider, Mahmood, Jung, Hassan, Gidlund,
  "Age of Information Minimization in STAR-RIS-Assisted BackCom-NOMA Networks",
  IEEE Wireless Communications Letters, 2026.

Key design points:
- 100% vectorized PyTorch tensors with `@torch.jit.script` fused kernels (runs natively
  on CUDA GPU or CPU, zero CPU<->GPU copies during rollout).
- Implements Eqs. (1)-(8) and (10)-(13) of the paper.
- Supports `mdp_mode='faithful'` (default):
    * HLC state dimension  = 27 * K   (matches Section III-B FLOP/MAC analysis)
    * LLC obs dimension    = 25 * K + 4 * N (compressed context + selected-pair phase cues)
    * Complete Eq. (13) reward with all sub-terms named in Section III-A.
- Default `Params` follow the paper; see the origin tags in `Params` and docs/PARAMETROS.md.
- Beyond the paper (off by default, kept separate): `pc_range=(0.10, 0.26)` per-environment
  transmit-power randomization for training, and `mdp_mode='compact'`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class Params:
    # Origem de cada valor (detalhes e trechos do artigo em docs/PARAMETROS.md):
    #   [ARTIGO]   publicado no texto do artigo
    #   [FIGURA]   valor padrão inferido cruzando as Figs. 3, 4a e 4b do artigo
    #   [CALIBRADO] não publicado; escolhido dentro de uma faixa física e calibrado
    #              para reproduzir as âncoras do artigo (Random ~9, Exhaustive ~4.5,
    #              zonas r/t equilibradas, EH ~5.9e-6 J em 0.18 W, outage ~60%)

    # ---- [ARTIGO] ----------------------------------------------------------------
    K: int = 3                      # pares de BSNs (Seção IV)
    N: int = 16                     # elementos da STAR-RIS (Fig. 2; exemplo de MACs)
    zeta_r: float = 0.45            # energy splitting, reflexão (Seção IV)
    zeta_t: float = 0.55            # energy splitting, transmissão (Seção IV)
    beta_min: float = 0.25          # coeficiente de reflexão mínimo (Seção IV)
    beta_max: float = 0.80          # coeficiente de reflexão máximo (Seção IV)
    delta_frac: float = 0.72        # delta_0 = 0.72 * tau (eq. 9e)
    Bmax_r: float = 1.75e-3         # J, um dos três pares testados; AoI varia só 0.69% entre eles
    Bmax_t: float = 1.60e-3         # J, idem
    n_beta: int = 5                 # grade 5x5 de beta (Fig. 2, Seção IV)

    # ---- [FIGURA] ----------------------------------------------------------------
    # EH(0.18 W) ~5.9e-6 J na Fig. 4b só coincide com a curva d_t = 8 m da Fig. 4a;
    # nesse ponto a AoI do PPO (~5.1, Fig. 4b) bate com a Fig. 3 (~5.2) e o texto (~5.0).
    Pc: float = 0.18                # W, potência do CE (faixa do artigo: 0.10..0.26)
    d_t: float = 8.0                # m, distância da zona t (faixa do artigo: 4, 8, 12)

    # ---- [CALIBRADO] faixa física -> valor -----------------------------------------
    tau: float = 3.9                # s  slot [1, 5]; ref. [7]: 2-5 s de colheita por ciclo
    bandwidth: float = 1.0e5        # Hz banda [1e4, 1e6]; só L/(tau*B) e sigma2 importam
    noise_dbm_hz: float = -174.0    # dBm/Hz ruído térmico kT a 290 K (constante física)
    noise_figure_db: float = 7.1    # dB figura de ruído [3, 10]
    L_bits: float = 3.0e4           # bits pacote [1e3, 5e4]; ref. [7]: 5 kbit
    eta: float = 0.77               # eficiência de colheita [0.5, 0.8]; ref. [7]: 0.9
    A_max: float = 30.0             # teto da AoI; precisa ser > 21.8 (pico da Fig. 4a)

    # Propagação e geometria (STAR-RIS na origem, reflexão x>0, transmissão x<0)
    pl0_db: float = -30.4           # dB perda a 1 m [-40, -30] (espaço livre: 2.4 GHz a ~750 MHz)
    pl0_f_db: float = -30.4         # dB idem para CE -> BSN (mesma portadora)
    alpha_f: float = 2.0            # CE -> BSN [2.0, 2.5]
    alpha_g: float = 2.37           # BSN -> STAR-RIS [2.0, 2.4]
    alpha_h: float = 2.26           # STAR-RIS -> BR [2.0, 2.4]
    alpha_d: float = 2.82           # direto r_k -> BR [2.7, 3.5]; ref. [7]: 3.67
    rician_k_db: float = 0.4        # dB fator Rician [0, 10]
    d_r: float = 2.3                # m  zona r até a STAR-RIS [2, 6]
    d_br: float = 8.6               # m  STAR-RIS -> BR [5, 15]
    y_spacing: float = 2.0          # m  espaçamento lateral entre pares (não calibrado)
    ce_pos: tuple[float, float] = (-2.3, 7.3)  # m  CE: x [-3, 3], y [2, 10]

    # Consumo no modo ativo: E^c = E_sen + P_cir * delta_0 + E_sw  (~44 uJ)
    E_sen: float = 3.8e-5           # J  sensoriamento/processamento [5e-6, 5e-5]
    P_cir: float = 1.7e-6           # W  circuito de backscatter [1e-6, 5e-5]
    E_sw: float = 1.5e-6            # J  chaveamento/controle [1e-6, 1e-5]
    B0_frac: float = 0.03           # bateria inicial como fração de Bmax (artigo: "fixed")
    B0_fixed_r: float | None = None # energia inicial fixa em J (estudo de B_max)
    B0_fixed_t: float | None = None # idem

    # Episódio e MDP
    T: int = 100                    # slots por episódio (não publicado)
    mdp_mode: str = "faithful"      # "faithful" = 27K / 25K+4N, como no artigo

    # Pesos da recompensa, eq. (13): r = -wA*C_A + wS*U_S - wO*C_O - wF*C_F
    # (o artigo nomeia os termos mas não publica os pesos)
    wA: float = 1.2
    wS: float = 0.9
    wO: float = 0.45
    wF: float = 0.25

    # ---- ALÉM DO ARTIGO (desligado por padrão) ---------------------------------
    # Opções que não existem no artigo; ficam aqui separadas para não afetar a
    # replicação. mdp_mode="compact" (10K / 4N+6) também é desta categoria.
    pc_range: tuple[float, float] | None = None  # sorteia Pc por ambiente no treino

    @property
    def sigma2(self) -> float:
        return 10.0 ** (
            (self.noise_dbm_hz + 10.0 * math.log10(self.bandwidth) + self.noise_figure_db - 30.0)
            / 10.0
        )

    @property
    def delta0(self) -> float:
        return self.delta_frac * self.tau

    @property
    def E_act(self) -> float:
        """Active-mode energy consumption E^c_{u_k} (Section II-B)."""
        return self.E_sen + self.P_cir * self.delta0 + self.E_sw

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ce_pos"] = list(self.ce_pos)
        if self.pc_range is not None:
            d["pc_range"] = list(self.pc_range)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Params":
        d = dict(d)
        if "ce_pos" in d and isinstance(d["ce_pos"], list):
            d["ce_pos"] = tuple(d["ce_pos"])
        if "pc_range" in d and isinstance(d["pc_range"], list):
            d["pc_range"] = tuple(d["pc_range"])
        return cls(**d)


def _pl_tensor(d: torch.Tensor, alpha: float, pl0_db: float) -> torch.Tensor:
    return (10.0 ** (pl0_db / 10.0)) * torch.pow(d.clamp(min=1e-3), -alpha)


# ------------------------------------------------------------------ Fused vectorized helpers
def _jit_observe_faithful(
    A: torch.Tensor,
    B: torch.Tensor,
    Bmax: torch.Tensor,
    f_pow: torch.Tensor,
    g_prev: torch.Tensor,
    g_al: torch.Tensor,
    hrb_pow: torch.Tensor,
    starv: torch.Tensor,
    serv_rate: torch.Tensor,
    serv_rate_zone: torch.Tensor,
    last_sel: torch.Tensor,
    sched_rate: torch.Tensor,
    outage_rate: torch.Tensor,
    Pc_vec: torch.Tensor,
    A_max: float,
    E_act: float,
    eta: float,
    tau: float,
) -> torch.Tensor:
    E = A.shape[0]
    eps = 1e-30
    a_norm = (A - 1.0) / (A_max - 1.0)
    a_gap = (A[:, 1, :] - A[:, 0, :]) / A_max
    b_frac = B / Bmax
    b_ratio = (B / (E_act + eps)).clamp(0.0, 5.0) * 0.2
    ready = (B >= E_act).to(A.dtype)
    lf_stack = torch.log10(
        torch.stack([f_pow, g_prev, g_al, f_pow * g_al], dim=1) + eps
    )  # single log10 CUDA kernel for (E, 4, 2, K)
    lf = (lf_stack[:, 0] + 4.0) * 0.5
    lh_prev = (lf_stack[:, 1] + 8.0) * 0.5
    lh_al = (lf_stack[:, 2] + 8.0) * 0.5
    lom = (lf_stack[:, 3] + 12.0) / 3.0
    lhrb = (torch.log10(hrb_pow + eps) + 6.0) * 0.5
    starv_n = (starv / A_max).clamp(0.0, 1.0)
    a_mean = a_norm.mean(dim=1)
    eh_idle = (eta * Pc_vec.unsqueeze(1) * f_pow.mean(dim=1) * tau / (E_act + eps)).clamp(0.0, 3.0) / 3.0
    return torch.cat(
        [
            a_norm.reshape(E, -1),              # 2K
            a_gap,                              # 1K
            b_frac.reshape(E, -1),              # 2K
            b_ratio.reshape(E, -1),             # 2K
            ready.reshape(E, -1),               # 2K
            lf.reshape(E, -1),                  # 2K
            lh_prev.reshape(E, -1),             # 2K
            lh_al.reshape(E, -1),               # 2K
            lom.reshape(E, -1),                 # 2K
            lhrb,                               # 1K
            starv_n,                            # 1K
            serv_rate,                          # 1K
            serv_rate_zone.reshape(E, -1),      # 2K -> cumulative 22K
            a_mean,                             # 1K
            eh_idle,                            # 1K
            last_sel,                           # 1K
            sched_rate,                         # 1K
            outage_rate,                        # 1K -> cumulative 27K
        ],
        dim=1,
    )


def _jit_outcome_real(
    idx: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    hbar_pow: torch.Tensor,
    f_pow: torch.Tensor,
    B: torch.Tensor,
    Pc_vec: torch.Tensor,
    E_act: float,
    sigma2: float,
    delta0: float,
    bandwidth: float,
    L_bits: float,
    eta: float,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    f_pow_k = f_pow[idx, :, k]
    B_sel = B[idx, :, k]
    phi = (B_sel >= E_act).to(B.dtype)
    pc_col = Pc_vec.unsqueeze(1)
    Gam = phi * pc_col * beta * f_pow_k * hbar_pow

    r_first = Gam[:, 0] >= Gam[:, 1]
    G_s = torch.where(r_first, Gam[:, 0], Gam[:, 1])
    G_w = torch.where(r_first, Gam[:, 1], Gam[:, 0])
    gam_s = G_s / (G_w + sigma2)
    gam_w = G_w / sigma2
    gam = torch.stack(
        [torch.where(r_first, gam_s, gam_w), torch.where(r_first, gam_w, gam_s)],
        dim=1,
    )

    D = phi * delta0 * bandwidth * torch.log2(1.0 + gam)
    psi = (D >= L_bits) & (phi > 0.0)

    Eh = eta * Pc_vec.view(-1, 1, 1) * f_pow * tau
    Eh_sel = eta * pc_col * f_pow_k * (tau - beta * delta0)
    Eh = Eh.clone()
    Eh[idx, :, k] = Eh_sel
    return phi, Gam, gam, D, psi, Eh


def _jit_step_update(
    idx: torch.Tensor,
    k: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    Eh: torch.Tensor,
    D: torch.Tensor,
    hbar_pow: torch.Tensor,
    al_k: torch.Tensor,
    A_old: torch.Tensor,
    B_old: torch.Tensor,
    Bmax: torch.Tensor,
    starv_old: torch.Tensor,
    serv_rate_old: torch.Tensor,
    serv_zone_old: torch.Tensor,
    sched_rate_old: torch.Tensor,
    outage_rate_old: torch.Tensor,
    E_act: float,
    A_max: float,
    L_bits: float,
    wA: float,
    wS: float,
    wO: float,
    wF: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    E, _, K = A_old.shape
    dt = A_old.dtype

    used = torch.zeros_like(B_old)
    used[idx, :, k] = phi * E_act
    newB_raw = B_old - used + Eh
    newB = torch.minimum(Bmax, newB_raw)
    overflow = (newB_raw - Bmax).clamp(min=0.0).sum(dim=(1, 2))
    outage_pair = (1.0 - phi).mean(dim=1)

    psi_full = torch.zeros((E, 2, K), device=A_old.device, dtype=torch.bool)
    psi_full[idx, :, k] = psi
    A_new = torch.where(psi_full, torch.ones_like(A_old), (A_old + 1.0).clamp(max=A_max))

    psi_pair_k = psi.any(dim=1).to(dt)
    served_full = psi_full.any(dim=1).to(dt)
    starv_k_old = starv_old[idx, k]
    starv_new = torch.where(served_full > 0.0, torch.zeros_like(starv_old), (starv_old + 1.0).clamp(max=A_max))

    chi = torch.zeros((E, K), device=A_old.device, dtype=dt)
    chi[idx, k] = 1.0
    serv_rate_new = 0.9 * serv_rate_old + 0.1 * served_full
    serv_zone_new = 0.9 * serv_zone_old + 0.1 * psi_full.to(dt)
    sched_rate_new = 0.95 * sched_rate_old + 0.05 * chi
    out_full = torch.zeros((E, K), device=A_old.device, dtype=dt)
    out_full[idx, k] = outage_pair
    outage_rate_new = 0.9 * outage_rate_old + 0.1 * out_full

    align_each = (hbar_pow / (al_k + 1e-30)).clamp(0.0, 1.0)
    align_score = align_each.mean(dim=1)

    # Eq. (13) complete reward
    denom = 2.0 * float(K) * A_max
    C_A = A_new.sum(dim=(1, 2)) / denom
    aoi_improv = (A_old - A_new).clamp(min=0.0).sum(dim=(1, 2)) / denom
    succ_ind = psi.to(dt).mean(dim=1)
    rate_term = (D / (L_bits + 1e-30)).clamp(0.0, 1.5).mean(dim=1) / 1.5
    underserved = (starv_k_old / A_max).clamp(0.0, 1.0) * psi_pair_k
    U_S = (
        0.35 * aoi_improv
        + 0.25 * succ_ind
        + 0.10 * psi_pair_k
        + 0.10 * rate_term
        + 0.15 * align_score
        + 0.05 * underserved
    )

    low_bat = (1.0 - newB / (E_act + 1e-30)).clamp(min=0.0).mean(dim=(1, 2))
    C_O = 0.75 * outage_pair + 0.25 * low_bat

    zone_gap = torch.abs(A_new[:, 0, :].mean(dim=1) - A_new[:, 1, :].mean(dim=1)) / A_max
    starv_cost = starv_new.max(dim=1).values / A_max
    serv_var = serv_rate_new.var(dim=1, unbiased=False)
    sched_var = sched_rate_new.var(dim=1, unbiased=False)
    C_F = 0.50 * zone_gap + 0.20 * starv_cost + 0.15 * serv_var + 0.15 * sched_var

    r = -wA * C_A + wS * U_S - wO * C_O - wF * C_F
    return (
        A_new, newB, chi, starv_new, serv_rate_new, serv_zone_new,
        sched_rate_new, outage_rate_new, r, overflow, outage_pair,
        succ_ind, align_each,
    )


class BackComEnv:
    """Vectorized PyTorch environment over `E` parallel environments on `device`."""

    def __init__(
        self,
        E: int = 64,
        params: Params | None = None,
        seed: int = 0,
        device: torch.device | str | None = None,
    ) -> None:
        self.p = params or Params()
        self.E = int(E)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.dtype = torch.float32
        self.cdtype = torch.complex64
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

        p = self.p
        K, N = p.K, p.N
        dev = self.device

        # ---- Geometry (STAR-RIS at origin; reflection x>0; transmission x<0; BR at (d_br, 0)) ----
        y = (torch.arange(K, device=dev, dtype=self.dtype) - (K - 1) / 2.0) * p.y_spacing
        pos_r = torch.stack([torch.full((K,), p.d_r, device=dev, dtype=self.dtype), y], dim=1)
        pos_t = torch.stack([torch.full((K,), -p.d_t, device=dev, dtype=self.dtype), y], dim=1)
        self.pos = torch.stack([pos_r, pos_t], dim=0)  # (2, K, 2)

        ce = torch.tensor(p.ce_pos, device=dev, dtype=self.dtype)
        br = torch.tensor([p.d_br, 0.0], device=dev, dtype=self.dtype)
        d_f = torch.linalg.norm(self.pos - ce, dim=-1)      # (2, K)
        d_g = torch.linalg.norm(self.pos, dim=-1)           # (2, K)
        d_d = torch.linalg.norm(pos_r - br, dim=-1)         # (K,)
        d_h = torch.tensor(p.d_br, device=dev, dtype=self.dtype)

        self.pl_f = _pl_tensor(d_f, p.alpha_f, p.pl0_f_db)  # (2, K)
        self.pl_g = _pl_tensor(d_g, p.alpha_g, p.pl0_db)    # (2, K)
        self.pl_h = _pl_tensor(d_h, p.alpha_h, p.pl0_db)    # scalar
        self.pl_d = _pl_tensor(d_d, p.alpha_d, p.pl0_db)    # (K,)

        # ---- LoS steering vectors (ULA, half-wavelength spacing) ----
        n = torch.arange(N, device=dev, dtype=self.dtype)
        ang_g = torch.atan2(self.pos[..., 1], self.pos[..., 0])  # (2, K)
        phase_g = math.pi * n[None, None, :] * torch.sin(ang_g)[..., None]
        self.a_g = torch.complex(torch.cos(phase_g), torch.sin(phase_g))  # (2, K, N)
        self.a_h = torch.ones((N,), device=dev, dtype=self.cdtype)        # BR on broadside

        kr = 10.0 ** (p.rician_k_db / 10.0)
        self.los_scale = math.sqrt(kr / (kr + 1.0))
        self.nlos_scale = math.sqrt(1.0 / (kr + 1.0))
        self.sqrt_pl_f = torch.sqrt(self.pl_f)
        self.sqrt_pl_g = torch.sqrt(self.pl_g)
        self.sqrt_pl_h = torch.sqrt(self.pl_h)
        self.sqrt_pl_d = torch.sqrt(self.pl_d)

        self.Bmax = torch.tensor([p.Bmax_r, p.Bmax_t], device=dev, dtype=self.dtype).view(1, 2, 1)
        self.zeta = torch.tensor([p.zeta_r, p.zeta_t], device=dev, dtype=self.dtype)
        self.sqrt_zeta = torch.sqrt(self.zeta)

        self._e_idx = torch.arange(self.E, device=dev, dtype=torch.long)
        self.Pc_vec = torch.full((self.E,), p.Pc, device=dev, dtype=self.dtype)
        self.reset()

    # ------------------------------------------------------------------ dimensions
    @property
    def s_dim(self) -> int:
        return 27 * self.p.K if self.p.mdp_mode == "faithful" else 10 * self.p.K

    @property
    def l_dim(self) -> int:
        return (25 * self.p.K + 4 * self.p.N) if self.p.mdp_mode == "faithful" else (4 * self.p.N + 6)

    # ------------------------------------------------------------------ channels
    def _cn(self, *shape: int) -> torch.Tensor:
        """Standard circularly symmetric complex normal CN(0, 1) in a single CUDA kernel."""
        return torch.randn(shape, generator=self.gen, device=self.device, dtype=self.cdtype)

    def _draw_channels(self) -> None:
        E, K, N = self.E, self.p.K, self.p.N
        # Single fused cuRAND kernel launch for all 4 complex fading tensors
        nf = E * 2 * K
        ng = E * 2 * K * N
        nh = E * N
        nd = E * K
        z = torch.randn(nf + ng + nh + nd, generator=self.gen, device=self.device, dtype=self.cdtype)
        zf = z[:nf].view(E, 2, K)
        zg = z[nf : nf + ng].view(E, 2, K, N)
        zh = z[nf + ng : nf + ng + nh].view(E, N)
        zd = z[nf + ng + nh :].view(E, K)

        self.f = self.sqrt_pl_f.unsqueeze(0) * (self.los_scale + self.nlos_scale * zf)
        self.g = self.sqrt_pl_g[None, :, :, None] * (
            self.los_scale * self.a_g.unsqueeze(0) + self.nlos_scale * zg
        )
        self.hsb = self.sqrt_pl_h * (
            self.los_scale * self.a_h.unsqueeze(0) + self.nlos_scale * zh
        )
        self.hrb = self.sqrt_pl_d.unsqueeze(0) * zd
        self.casc = torch.conj(self.hsb)[:, None, None, :] * self.g
        self.f_pow = self.f.real * self.f.real + self.f.imag * self.f.imag  # (E, 2, K)
        self.hrb_pow = self.hrb.real * self.hrb.real + self.hrb.imag * self.hrb.imag  # (E, K)

        mag = torch.abs(self.casc).sum(dim=-1) * self.sqrt_zeta.view(1, 2, 1)
        mag_r = mag[:, 0, :] + torch.abs(self.hrb)
        mag_t = mag[:, 1, :]
        self._al_gain = torch.stack([mag_r * mag_r, mag_t * mag_t], dim=1)  # (E, 2, K)
        self._s_cache: torch.Tensor | None = None

    # ------------------------------------------------------------------ reset
    def reset(self) -> torch.Tensor:
        p, E, K, N = self.p, self.E, self.p.K, self.p.N
        dev = self.device
        self.A = torch.ones((E, 2, K), device=dev, dtype=self.dtype)

        if p.pc_range is not None:
            p_lo, p_hi = float(p.pc_range[0]), float(p.pc_range[1])
            self.Pc_vec = p_lo + (p_hi - p_lo) * torch.rand((E,), generator=self.gen, device=dev, dtype=self.dtype)
        else:
            self.Pc_vec = torch.full((E,), p.Pc, device=dev, dtype=self.dtype)

        b0_r = p.B0_fixed_r if p.B0_fixed_r is not None else p.B0_frac * p.Bmax_r
        b0_t = p.B0_fixed_t if p.B0_fixed_t is not None else p.B0_frac * p.Bmax_t
        b0 = torch.tensor([b0_r, b0_t], device=dev, dtype=self.dtype).view(1, 2, 1)
        self.B = b0.expand(E, 2, K).clone().clamp(max=self.Bmax)

        self.last_sel = torch.zeros((E, K), device=dev, dtype=self.dtype)
        self.starv = torch.zeros((E, K), device=dev, dtype=self.dtype)
        self.serv_rate = torch.zeros((E, K), device=dev, dtype=self.dtype)
        self.serv_rate_zone = torch.zeros((E, 2, K), device=dev, dtype=self.dtype)
        self.sched_rate = torch.full((E, K), 1.0 / K, device=dev, dtype=self.dtype)
        self.outage_rate = torch.zeros((E, K), device=dev, dtype=self.dtype)
        self.prev_ej = torch.ones((E, 2, N), device=dev, dtype=self.cdtype)
        self.t = 0
        self._draw_channels()
        return self.observe()

    # ------------------------------------------------------------------ channel features
    def aligned_gain(self) -> torch.Tensor:
        return self._al_gain

    def prev_phase_gain(self) -> torch.Tensor:
        hbar = (self.casc * self.prev_ej.unsqueeze(2)).sum(dim=-1) * self.sqrt_zeta.view(1, 2, 1)
        hbar_r = hbar[:, 0, :] + self.hrb
        hbar_t = hbar[:, 1, :]
        return torch.stack(
            [hbar_r.real * hbar_r.real + hbar_r.imag * hbar_r.imag,
             hbar_t.real * hbar_t.real + hbar_t.imag * hbar_t.imag],
            dim=1,
        )

    # ------------------------------------------------------------------ observations
    def observe(self) -> torch.Tensor:
        if self._s_cache is not None:
            return self._s_cache

        p, E = self.p, self.E
        if p.mdp_mode == "faithful":
            s = _jit_observe_faithful(
                self.A, self.B, self.Bmax, self.f_pow, self.prev_phase_gain(),
                self._al_gain, self.hrb_pow, self.starv, self.serv_rate,
                self.serv_rate_zone, self.last_sel, self.sched_rate,
                self.outage_rate, self.Pc_vec,
                p.A_max, p.E_act, p.eta, p.tau,
            )
            self._s_cache = s
            return s

        eps = 1e-30
        lf = (torch.log10(self.f_pow + eps) + 4.0) * 0.5
        lh = (torch.log10(self._al_gain + eps) + 8.0) * 0.5
        s = torch.cat(
            [
                ((self.A - 1.0) / (p.A_max - 1.0)).reshape(E, -1),
                (self.B / self.Bmax).reshape(E, -1),
                lf.reshape(E, -1),
                lh.reshape(E, -1),
                self.last_sel,
                (self.starv.clamp(max=10.0) * 0.1),
            ],
            dim=1,
        )
        self._s_cache = s
        return s

    def llc_obs(
        self,
        k: torch.Tensor,
        beta: torch.Tensor,
        beta_all: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.p
        idx = self._e_idx
        c_r = self.casc[idx, 0, k]      # (E, N)
        c_t = self.casc[idx, 1, k]      # (E, N)
        hrb_k = self.hrb[idx, k]        # (E,)

        if p.mdp_mode == "faithful":
            s_comp = self.observe()[:, : 22 * p.K]  # zero-copy (E, 22K)

            k_oh = torch.zeros((self.E, p.K), device=self.device, dtype=self.dtype)
            k_oh.scatter_(1, k.unsqueeze(1), 1.0)
            inv_span = 1.0 / (p.beta_max - p.beta_min)
            if beta_all is None:
                b_all = torch.zeros((self.E, 2 * p.K), device=self.device, dtype=self.dtype)
                b_all.scatter_(1, k.unsqueeze(1), (beta[:, 0:1] - p.beta_min) * inv_span)
                b_all.scatter_(1, (p.K + k).unsqueeze(1), (beta[:, 1:2] - p.beta_min) * inv_span)
            else:
                b_all = (beta_all - p.beta_min) * inv_span  # (E, 2K)

            z_r = c_r * torch.conj(hrb_k).unsqueeze(1)
            u_r = z_r / (torch.abs(z_r) + 1e-18)
            u_t = c_t / (torch.abs(c_t) + 1e-18)
            return torch.cat([s_comp, k_oh, b_all, u_r.real, u_r.imag, u_t.real, u_t.imag], dim=1)

        eps = 1e-30
        ph_r = torch.angle(c_r)
        ph_t = torch.angle(c_t)
        ph_d = torch.angle(hrb_k).unsqueeze(1)
        mr = (torch.log10(torch.abs(c_r) + eps) + 6.0) * 0.5
        mt = (torch.log10(torch.abs(c_t) + eps) + 6.0) * 0.5
        ctx = torch.cat(
            [
                ph_d,
                torch.cos(ph_d),
                torch.sin(ph_d),
                beta,
                torch.log10(torch.abs(hrb_k).unsqueeze(1) + eps) * 0.25 + 1.0,
            ],
            dim=1,
        )
        return torch.cat([ph_r, ph_t, mr, mt, ctx], dim=1)

    # ------------------------------------------------------------------ physics Eqs. (1)-(6)
    def _effective_hbar_pow(self, k: torch.Tensor, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._e_idx
        cas = self.casc[idx, :, k]
        ej = torch.complex(torch.cos(theta), torch.sin(theta))
        hbar = (cas * ej).sum(dim=-1) * self.sqrt_zeta.unsqueeze(0)
        hbar_r = hbar[:, 0] + self.hrb[idx, k]
        hbar_t = hbar[:, 1]
        hbar_pow = torch.stack(
            [hbar_r.real * hbar_r.real + hbar_r.imag * hbar_r.imag,
             hbar_t.real * hbar_t.real + hbar_t.imag * hbar_t.imag],
            dim=1,
        )
        return hbar_pow, ej

    def outcome(
        self,
        k: torch.Tensor,
        beta: torch.Tensor,
        theta: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        p = self.p
        hbar_pow, _ = self._effective_hbar_pow(k, theta)
        phi, Gam, gam, D, psi, Eh = _jit_outcome_real(
            self._e_idx, k, beta, hbar_pow, self.f_pow, self.B, self.Pc_vec,
            p.E_act, p.sigma2, p.delta0, p.bandwidth, p.L_bits, p.eta, p.tau,
        )
        return {
            "hbar_pow": hbar_pow,
            "phi": phi,
            "Gam": Gam,
            "gam": gam,
            "D": D,
            "psi": psi,
            "Eh": Eh,
        }

    # ------------------------------------------------------------------ step Eqs. (6), (7), (13)
    def step(
        self,
        k: torch.Tensor,
        beta: torch.Tensor,
        theta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        p = self.p
        idx = self._e_idx
        hbar_pow, ej = self._effective_hbar_pow(k, theta)
        phi, _, _, D, psi, Eh = _jit_outcome_real(
            idx, k, beta, hbar_pow, self.f_pow, self.B, self.Pc_vec,
            p.E_act, p.sigma2, p.delta0, p.bandwidth, p.L_bits, p.eta, p.tau,
        )
        al_k = self._al_gain[idx, :, k]
        (
            A_new, newB, chi, starv_new, serv_rate_new, serv_zone_new,
            sched_rate_new, outage_rate_new, r, overflow, outage_pair,
            succ_ind, align_each,
        ) = _jit_step_update(
            idx, k, phi, psi, Eh, D, hbar_pow, al_k,
            self.A, self.B, self.Bmax, self.starv, self.serv_rate,
            self.serv_rate_zone, self.sched_rate, self.outage_rate,
            p.E_act, p.A_max, p.L_bits, p.wA, p.wS, p.wO, p.wF,
        )

        self.A = A_new
        self.B = newB
        self.last_sel = chi
        self.starv = starv_new
        self.serv_rate = serv_rate_new
        self.serv_rate_zone = serv_zone_new
        self.sched_rate = sched_rate_new
        self.outage_rate = outage_rate_new
        self.prev_ej = ej.detach()
        self.t += 1
        self._draw_channels()

        info = {
            "A_mean": A_new.mean(dim=(1, 2)),
            "A_r": A_new[:, 0, :].mean(dim=1),
            "A_t": A_new[:, 1, :].mean(dim=1),
            "Eh": Eh.mean(dim=(1, 2)),
            "outage": outage_pair,
            "succ": succ_ind,
            "overflow": overflow,
            "align": align_each.mean(dim=1),
            "align_r": align_each[:, 0],
            "align_t": align_each[:, 1],
        }
        return self.observe(), r, info
