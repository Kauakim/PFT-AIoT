"""
GPU-accelerated Off-Policy HDRL benchmark agents in PyTorch:
  - HDRL-SAC (`algo='sac'`): Soft Actor-Critic with state-dependent SquashedGaussian actors
      (matches paper online complexity O(n_h(58K + 8N) + 2*n_h^2)), Twin-Q critics, automatic
      per-dimension entropy temperature tuning, and GPU-resident Replay Buffers.
  - HDRL-TD3 (`algo='td3'`): Twin-Delayed DDPG with DeterministicActors
      (matches paper online complexity O(n_h(55K + 6N) + 2*n_h^2)), Twin-Q critics, target
      policy smoothing, delayed actor updates, and GPU-resident Replay Buffers.

Key architectural refinements for faithful off-policy convergence (Item 1):
  1. Deployed actors `piH` (27K -> 3K) and `piL` (25K+4N -> 2N) keep the exact paper dimensions
     and online MAC/FLOP counts.
  2. Offline HLC Twin-Q critic `SimplexHLCQCritic` maps `a_H[:K]` via a smooth temperature-scaled
     softmax simplex (preserving `argmax(a_H[:K])` identically) and `a_H[K:]` to `[0, 1]^{2K}`,
     giving `piH` smooth gradients across pair-switching boundaries and reflection coefficients.
  3. Offline LLC Twin-Q critic `PeriodicPhaseTwinQCritic` slices active-pair local phase cues
     from `o_L` and embeds phase actions onto the unit circle `(cos(theta), sin(theta))` with
     non-saturating scale `theta = 1.25 * pi * a_L`.
  4. Dimension-normalized log-probabilities in SAC keep the entropy-to-Q ratio scale-invariant
     across `3K` and `2N`, and zero inner-loop `.item()` calls eliminate CUDA stream stalls.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env import BackComEnv
from ..networks import (
    DeterministicActor,
    GPUReplayBuffer,
    SquashedGaussianActor,
    TwinQCritic,
)
from .base import BaseHDRLAgent

PHASE_SCALE = 1.25 * math.pi  # covers [-pi, pi] inside a_L in [-0.8, 0.8] (no tanh saturation)


def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


class SimplexHLCQCritic(nn.Module):
    """Offline Twin-Q critic for HLC that embeds discrete pair priorities onto the smooth
    probability simplex and reflection actions onto [0, 1] for differentiable actor gradients."""

    def __init__(self, obs_dim: int, K: int, hidden: int = 256) -> None:
        super().__init__()
        self.K = int(K)
        self.inner = TwinQCritic(obs_dim, 3 * self.K, hidden=hidden)

    def _embed(self, aH: torch.Tensor) -> torch.Tensor:
        p_simplex = torch.softmax(3.5 * aH[:, : self.K], dim=-1)
        u_beta = 0.5 * (aH[:, self.K :] + 1.0)
        return torch.cat([p_simplex, u_beta], dim=-1)

    def forward(self, s: torch.Tensor, aH: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inner(s, self._embed(aH))

    def q1_only(self, s: torch.Tensor, aH: torch.Tensor) -> torch.Tensor:
        return self.inner.q1_only(s, self._embed(aH))


class PeriodicPhaseTwinQCritic(nn.Module):
    """Offline Twin-Q critic for LLC STAR-RIS phases.
    Slices local active-pair cues from `o_L` and maps `a_L` -> `(cos(theta), sin(theta))`
    so Q_L is smooth and 2*pi-periodic with non-vanishing gradients everywhere.
    """

    def __init__(self, cue_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.cue_dim = int(cue_dim)
        self.inner = TwinQCritic(self.cue_dim, 2 * act_dim, hidden=hidden)

    def _embed(self, oL: torch.Tensor, aL: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cues = oL[:, -self.cue_dim :]
        th = PHASE_SCALE * aL
        act_emb = torch.cat([torch.cos(th), torch.sin(th)], dim=-1)
        return cues, act_emb

    def forward(self, oL: torch.Tensor, aL: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cues, act_emb = self._embed(oL, aL)
        return self.inner(cues, act_emb)

    def q1_only(self, oL: torch.Tensor, aL: torch.Tensor) -> torch.Tensor:
        cues, act_emb = self._embed(oL, aL)
        return self.inner.q1_only(cues, act_emb)


class _BaseOffPolicyHDRL(BaseHDRLAgent):
    """Shared action decoding, GPU rollout collection, and GPU replay buffers for SAC & TD3."""

    mode = "hdrl"

    def __init__(
        self,
        env: BackComEnv,
        hidden: int = 256,
        seed: int = 0,
        lr: float = 6e-4,
        gamma: float = 0.95,
        gamma_llc: float = 0.0,
        tau: float = 0.005,
        batch_size: int = 512,
        buffer_size: int = 250_000,
        warmup_steps: int = 2000,
        updates_per_iter: int = 80,
        llc_mix: float = 0.08,
        T: int | None = None,
    ) -> None:
        super().__init__(env=env, seed=seed)
        self.hidden = int(hidden)
        self.lr0 = float(lr)
        self.gamma = float(gamma)
        self.gamma_llc = float(gamma_llc)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.warmup_steps = int(warmup_steps)
        self.updates_per_iter = int(updates_per_iter)
        self.llc_mix = float(llc_mix)
        self.T = int(T or self.p.T)

        K, N = self.p.K, self.p.N
        self.hdim = 3 * K
        self.ldim = 2 * N
        self.llc_cue_dim = (3 * K + 4 * N) if self.p.mdp_mode == "faithful" else env.l_dim

        self.buf_H = GPUReplayBuffer(self.buffer_size, env.s_dim, self.hdim, self.device, env.dtype)
        self.buf_L = GPUReplayBuffer(self.buffer_size, env.l_dim, self.ldim, self.device, env.dtype)
        self.total_steps = 0

    def _decode_hlc(self, aH: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p, K = self.p, self.p.K
        k = torch.argmax(aH[:, :K], dim=1)
        u = 0.5 * (aH[:, K:].clamp(-1.0, 1.0) + 1.0)
        beta_all = p.beta_min + (p.beta_max - p.beta_min) * u
        idx = torch.arange(aH.shape[0], device=aH.device)
        beta = torch.stack([beta_all[idx, k], beta_all[idx, K + k]], dim=1)
        return k, beta, beta_all

    def _decode_llc(self, aL: torch.Tensor) -> torch.Tensor:
        return torch.remainder(PHASE_SCALE * aL.clamp(-1.0, 1.0), 2.0 * math.pi).view(-1, 2, self.p.N)

    def _sample_actions(self, s: torch.Tensor, explore: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _collect_episode_to_buffer(self) -> dict[str, float]:
        env = self.env
        T = self.T
        s = env.reset()
        z = lambda: torch.zeros((), device=self.device, dtype=env.dtype)
        aoi_sum, aoi_r_sum, aoi_t_sum = z(), z(), z()
        eh_sum, out_sum, succ_sum, align_sum, rew_sum, ovf_sum = z(), z(), z(), z(), z(), z()

        with torch.inference_mode():
            for t in range(T):
                use_random = self.total_steps < self.warmup_steps
                if use_random:
                    aH = torch.empty((env.E, self.hdim), device=self.device, dtype=env.dtype).uniform_(-1.0, 1.0)
                    k, beta, beta_all = self._decode_hlc(aH)
                    oL = env.llc_obs(k, beta, beta_all=beta_all)
                    aL = torch.empty((env.E, self.ldim), device=self.device, dtype=env.dtype).uniform_(-1.0, 1.0)
                else:
                    aH, oL, aL = self._sample_actions(s, explore=True)
                    k, beta, _ = self._decode_hlc(aH)

                theta = self._decode_llc(aL)
                s_next, rH, info = env.step(k, beta, theta)
                rL = self.llc_mix * rH + (1.0 - self.llc_mix) * info["align"]

                done = torch.full((env.E,), 1.0 if t == T - 1 else 0.0, device=self.device, dtype=env.dtype)
                if self.gamma_llc > 0.0:
                    _, oL_next, _ = self._sample_actions(s_next, explore=False)
                else:
                    oL_next = oL

                self.buf_H.add_batch(s, aH, rH, s_next, done)
                self.buf_L.add_batch(oL, aL, rL, oL_next, done)
                self.total_steps += env.E

                aoi_sum += info["A_mean"].mean()
                aoi_r_sum += info["A_r"].mean()
                aoi_t_sum += info["A_t"].mean()
                eh_sum += info["Eh"].mean()
                out_sum += info["outage"].mean()
                succ_sum += info["succ"].mean()
                align_sum += info["align"].mean()
                ovf_sum += info["overflow"].sum()
                rew_sum += rH.mean()
                s = s_next

        return {
            "aoi": float(aoi_sum.item()) / T,
            "aoi_r": float(aoi_r_sum.item()) / T,
            "aoi_t": float(aoi_t_sum.item()) / T,
            "eh": float(eh_sum.item()) / T,
            "outage": float(out_sum.item()) / T,
            "succ": float(succ_sum.item()) / T,
            "align": float(align_sum.item()) / T,
            "overflow": float(ovf_sum.item()),
            "reward": float(rew_sum.item()) / T,
        }


class HDRLSACAgent(_BaseOffPolicyHDRL):
    """Hierarchical Soft Actor-Critic (HDRL-SAC) benchmark."""

    algo = "sac"

    def __init__(
        self,
        env: BackComEnv,
        hidden: int = 256,
        seed: int = 0,
        lr: float = 6e-4,
        gamma: float = 0.95,
        gamma_llc: float = 0.0,
        tau: float = 0.005,
        batch_size: int = 512,
        buffer_size: int = 250_000,
        warmup_steps: int = 2000,
        updates_per_iter: int = 80,
        llc_mix: float = 0.08,
        init_alpha: float = 0.05,
        T: int | None = None,
    ) -> None:
        super().__init__(
            env=env, hidden=hidden, seed=seed, lr=lr, gamma=gamma, gamma_llc=gamma_llc,
            tau=tau, batch_size=batch_size, buffer_size=buffer_size, warmup_steps=warmup_steps,
            updates_per_iter=updates_per_iter, llc_mix=llc_mix, T=T,
        )
        self.init_alpha = float(init_alpha)

        # HLC networks (per-dimension target entropy = -0.5)
        self.piH = SquashedGaussianActor(env.s_dim, self.hdim, hidden=self.hidden).to(self.device)
        self.QH = SimplexHLCQCritic(env.s_dim, self.p.K, hidden=self.hidden).to(self.device)
        self.QH_targ = copy.deepcopy(self.QH).to(self.device)
        self.log_alpha_H = nn.Parameter(torch.tensor(math.log(self.init_alpha), device=self.device))
        self.target_ent_H = -0.5

        # LLC networks (per-dimension target entropy = -0.85, init alpha_L = 0.02)
        self.piL = SquashedGaussianActor(env.l_dim, self.ldim, hidden=self.hidden).to(self.device)
        self.QL = PeriodicPhaseTwinQCritic(self.llc_cue_dim, self.ldim, hidden=self.hidden).to(self.device)
        self.QL_targ = copy.deepcopy(self.QL).to(self.device)
        self.log_alpha_L = nn.Parameter(torch.tensor(math.log(0.02), device=self.device))
        self.target_ent_L = -0.85

        self.opt_piH = torch.optim.Adam(self.piH.parameters(), lr=self.lr0)
        self.opt_QH = torch.optim.Adam(self.QH.parameters(), lr=self.lr0)
        self.opt_aH = torch.optim.Adam([self.log_alpha_H], lr=self.lr0)

        self.opt_piL = torch.optim.Adam(self.piL.parameters(), lr=self.lr0 * 1.5)
        self.opt_QL = torch.optim.Adam(self.QL.parameters(), lr=self.lr0 * 1.5)
        self.opt_aL = torch.optim.Adam([self.log_alpha_L], lr=self.lr0)

    def get_config(self) -> dict[str, Any]:
        return {
            "hidden": self.hidden, "seed": self.seed, "lr": self.lr0,
            "gamma": self.gamma, "gamma_llc": self.gamma_llc, "tau": self.tau,
            "batch_size": self.batch_size, "buffer_size": self.buffer_size,
            "warmup_steps": self.warmup_steps, "updates_per_iter": self.updates_per_iter,
            "llc_mix": self.llc_mix, "init_alpha": self.init_alpha, "T": self.T,
        }

    def model_state_dict(self) -> dict[str, Any]:
        return {
            "piH": self.piH.state_dict(), "QH": self.QH.state_dict(), "QH_targ": self.QH_targ.state_dict(),
            "piL": self.piL.state_dict(), "QL": self.QL.state_dict(), "QL_targ": self.QL_targ.state_dict(),
            "log_alpha_H": self.log_alpha_H.detach().clone(),
            "log_alpha_L": self.log_alpha_L.detach().clone(),
        }

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        self.piH.load_state_dict(state["piH"])
        self.QH.load_state_dict(state["QH"])
        self.QH_targ.load_state_dict(state["QH_targ"])
        self.piL.load_state_dict(state["piL"])
        self.QL.load_state_dict(state["QL"])
        self.QL_targ.load_state_dict(state["QL_targ"])
        with torch.no_grad():
            self.log_alpha_H.copy_(state["log_alpha_H"].to(self.device))
            self.log_alpha_L.copy_(state["log_alpha_L"].to(self.device))

    def optim_state_dict(self) -> dict[str, Any]:
        return {
            "opt_piH": self.opt_piH.state_dict(), "opt_QH": self.opt_QH.state_dict(), "opt_aH": self.opt_aH.state_dict(),
            "opt_piL": self.opt_piL.state_dict(), "opt_QL": self.opt_QL.state_dict(), "opt_aL": self.opt_aL.state_dict(),
        }

    def load_optim_state_dict(self, state: dict[str, Any]) -> None:
        self.opt_piH.load_state_dict(state["opt_piH"])
        self.opt_QH.load_state_dict(state["opt_QH"])
        self.opt_aH.load_state_dict(state["opt_aH"])
        self.opt_piL.load_state_dict(state["opt_piL"])
        self.opt_QL.load_state_dict(state["opt_QL"])
        self.opt_aL.load_state_dict(state["opt_aL"])

    def _sample_actions(self, s: torch.Tensor, explore: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aH, _ = self.piH.sample(s, deterministic=not explore)
        k, beta, beta_all = self._decode_hlc(aH)
        oL = self.env.llc_obs(k, beta, beta_all=beta_all)
        aL, _ = self.piL.sample(oL, deterministic=not explore)
        return aH, oL, aL

    @torch.inference_mode()
    def act_exec(self, s: torch.Tensor, deterministic: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aH, _ = self.piH.sample(s, deterministic=deterministic)
        k, beta, beta_all = self._decode_hlc(aH)
        oL = self.env.llc_obs(k, beta, beta_all=beta_all)
        aL, _ = self.piL.sample(oL, deterministic=deterministic)
        return k, beta, self._decode_llc(aL)

    def _sac_update_level(
        self,
        buf: GPUReplayBuffer,
        actor: SquashedGaussianActor,
        critic: nn.Module,
        critic_targ: nn.Module,
        log_alpha: nn.Parameter,
        target_ent_per_dim: float,
        opt_pi: torch.optim.Optimizer,
        opt_q: torch.optim.Optimizer,
        opt_a: torch.optim.Optimizer,
        gamma: float,
        act_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs, act, rew, nobs, done = buf.sample(self.batch_size)
        alpha = log_alpha.exp().detach()
        inv_dim = 1.0 / float(act_dim)

        with torch.no_grad():
            if gamma > 0.0:
                nact, nlogp = actor.sample(nobs, deterministic=False)
                nq1, nq2 = critic_targ(nobs, nact)
                nq = torch.min(nq1, nq2) - alpha * (nlogp * inv_dim)
                y = rew + gamma * (1.0 - done) * nq
            else:
                y = rew

        q1, q2 = critic(obs, act)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_q.step()

        pi_act, logp = actor.sample(obs, deterministic=False)
        logp_mean = logp * inv_dim
        pq1, pq2 = critic(obs, pi_act)
        pi_loss = (alpha * logp_mean - torch.min(pq1, pq2)).mean()
        opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt_pi.step()

        a_loss = -(log_alpha.exp() * (logp_mean.detach() + target_ent_per_dim)).mean()
        opt_a.zero_grad(set_to_none=True)
        a_loss.backward()
        opt_a.step()
        with torch.no_grad():
            log_alpha.clamp_(-6.0, -0.5)

        if gamma > 0.0:
            _soft_update(critic_targ, critic, self.tau)
        return q_loss.detach(), pi_loss.detach()

    def train_iteration(self, it: int, total_iters: int, lr_final_frac: float) -> dict[str, float]:
        frac = 1.0 - (1.0 - lr_final_frac) * it / max(total_iters - 1, 1)
        for opt in (self.opt_piH, self.opt_QH):
            for pg in opt.param_groups:
                pg["lr"] = self.lr0 * frac
        for opt in (self.opt_piL, self.opt_QL):
            for pg in opt.param_groups:
                pg["lr"] = self.lr0 * 1.5 * frac

        stats = self._collect_episode_to_buffer()
        z = lambda: torch.zeros((), device=self.device, dtype=torch.float32)
        qH_acc, piH_acc, qL_acc, piL_acc = z(), z(), z(), z()
        if self.buf_H.size >= self.batch_size:
            for _ in range(self.updates_per_iter):
                qh, pih = self._sac_update_level(
                    self.buf_H, self.piH, self.QH, self.QH_targ, self.log_alpha_H,
                    self.target_ent_H, self.opt_piH, self.opt_QH, self.opt_aH, self.gamma, self.hdim,
                )
                ql, pil = self._sac_update_level(
                    self.buf_L, self.piL, self.QL, self.QL_targ, self.log_alpha_L,
                    self.target_ent_L, self.opt_piL, self.opt_QL, self.opt_aL, self.gamma_llc, self.ldim,
                )
                qH_acc += qh; piH_acc += pih
                qL_acc += ql; piL_acc += pil
            inv_u = 1.0 / float(self.updates_per_iter)
            qH, piH = float(qH_acc.item()) * inv_u, float(piH_acc.item()) * inv_u
            qL, piL = float(qL_acc.item()) * inv_u, float(piL_acc.item()) * inv_u
        else:
            qH = piH = qL = piL = 0.0

        aH = float(self.log_alpha_H.exp().item())
        aL = float(self.log_alpha_L.exp().item())
        stats.update({"loss_H": piH, "loss_L": piL, "q_loss_H": qH, "q_loss_L": qL, "alpha_H": aH, "alpha_L": aL})
        return stats


class HDRLTD3Agent(_BaseOffPolicyHDRL):
    """Hierarchical Twin-Delayed Deep Deterministic Policy Gradient (HDRL-TD3) benchmark."""

    algo = "td3"

    def __init__(
        self,
        env: BackComEnv,
        hidden: int = 256,
        seed: int = 0,
        lr: float = 3e-4,
        gamma: float = 0.95,
        gamma_llc: float = 0.0,
        tau: float = 0.005,
        batch_size: int = 512,
        buffer_size: int = 250_000,
        warmup_steps: int = 10_000,
        updates_per_iter: int = 64,
        llc_mix: float = 0.08,
        expl_noise: float = 0.22,
        expl_noise_final: float = 0.08,
        policy_noise: float = 0.18,
        noise_clip: float = 0.35,
        policy_delay: int = 2,
        action_reg: float = 1e-3,
        T: int | None = None,
    ) -> None:
        super().__init__(
            env=env, hidden=hidden, seed=seed, lr=lr, gamma=gamma, gamma_llc=gamma_llc,
            tau=tau, batch_size=batch_size, buffer_size=buffer_size, warmup_steps=warmup_steps,
            updates_per_iter=updates_per_iter, llc_mix=llc_mix, T=T,
        )
        self.expl_noise = float(expl_noise)
        self.expl_noise_final = float(expl_noise_final)
        self._cur_expl_noise = self.expl_noise
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.action_reg = float(action_reg)
        self._upd_count = 0

        self.piH = DeterministicActor(env.s_dim, self.hdim, hidden=self.hidden).to(self.device)
        self.piH_targ = copy.deepcopy(self.piH).to(self.device)
        self.QH = SimplexHLCQCritic(env.s_dim, self.p.K, hidden=self.hidden).to(self.device)
        self.QH_targ = copy.deepcopy(self.QH).to(self.device)

        self.piL = DeterministicActor(env.l_dim, self.ldim, hidden=self.hidden).to(self.device)
        self.piL_targ = copy.deepcopy(self.piL).to(self.device)
        self.QL = PeriodicPhaseTwinQCritic(self.llc_cue_dim, self.ldim, hidden=self.hidden).to(self.device)
        self.QL_targ = copy.deepcopy(self.QL).to(self.device)

        # Keep LLC LR balanced with HLC LR for deterministic TD3 stability (no entropy term).
        self.opt_piH = torch.optim.Adam(self.piH.parameters(), lr=self.lr0)
        self.opt_QH = torch.optim.Adam(self.QH.parameters(), lr=self.lr0)
        self.opt_piL = torch.optim.Adam(self.piL.parameters(), lr=self.lr0)
        self.opt_QL = torch.optim.Adam(self.QL.parameters(), lr=self.lr0)

    def get_config(self) -> dict[str, Any]:
        return {
            "hidden": self.hidden, "seed": self.seed, "lr": self.lr0,
            "gamma": self.gamma, "gamma_llc": self.gamma_llc, "tau": self.tau,
            "batch_size": self.batch_size, "buffer_size": self.buffer_size,
            "warmup_steps": self.warmup_steps, "updates_per_iter": self.updates_per_iter,
            "llc_mix": self.llc_mix, "expl_noise": self.expl_noise,
            "expl_noise_final": self.expl_noise_final, "action_reg": self.action_reg,
            "policy_noise": self.policy_noise, "noise_clip": self.noise_clip,
            "policy_delay": self.policy_delay, "T": self.T,
        }

    def model_state_dict(self) -> dict[str, Any]:
        return {
            "piH": self.piH.state_dict(), "piH_targ": self.piH_targ.state_dict(),
            "QH": self.QH.state_dict(), "QH_targ": self.QH_targ.state_dict(),
            "piL": self.piL.state_dict(), "piL_targ": self.piL_targ.state_dict(),
            "QL": self.QL.state_dict(), "QL_targ": self.QL_targ.state_dict(),
            "upd_count": self._upd_count,
            "cur_expl_noise": self._cur_expl_noise,
        }

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        self.piH.load_state_dict(state["piH"])
        self.piH_targ.load_state_dict(state["piH_targ"])
        self.QH.load_state_dict(state["QH"])
        self.QH_targ.load_state_dict(state["QH_targ"])
        self.piL.load_state_dict(state["piL"])
        self.piL_targ.load_state_dict(state["piL_targ"])
        self.QL.load_state_dict(state["QL"])
        self.QL_targ.load_state_dict(state["QL_targ"])
        self._upd_count = int(state.get("upd_count", 0))
        self._cur_expl_noise = float(state.get("cur_expl_noise", self.expl_noise))

    def optim_state_dict(self) -> dict[str, Any]:
        return {
            "opt_piH": self.opt_piH.state_dict(), "opt_QH": self.opt_QH.state_dict(),
            "opt_piL": self.opt_piL.state_dict(), "opt_QL": self.opt_QL.state_dict(),
        }

    def load_optim_state_dict(self, state: dict[str, Any]) -> None:
        self.opt_piH.load_state_dict(state["opt_piH"])
        self.opt_QH.load_state_dict(state["opt_QH"])
        self.opt_piL.load_state_dict(state["opt_piL"])
        self.opt_QL.load_state_dict(state["opt_QL"])

    def _sample_actions(self, s: torch.Tensor, explore: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aH = self.piH(s)
        if explore:
            aH = (aH + self._cur_expl_noise * torch.randn_like(aH)).clamp(-1.0, 1.0)
        k, beta, beta_all = self._decode_hlc(aH)
        oL = self.env.llc_obs(k, beta, beta_all=beta_all)
        aL = self.piL(oL)
        if explore:
            aL = (aL + self._cur_expl_noise * torch.randn_like(aL)).clamp(-1.0, 1.0)
        return aH, oL, aL

    @torch.inference_mode()
    def act_exec(self, s: torch.Tensor, deterministic: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aH, _, aL = self._sample_actions(s, explore=not deterministic)
        k, beta, _ = self._decode_hlc(aH)
        return k, beta, self._decode_llc(aL)

    def _td3_update_level(
        self,
        buf: GPUReplayBuffer,
        actor: DeterministicActor,
        actor_targ: DeterministicActor,
        critic: nn.Module,
        critic_targ: nn.Module,
        opt_pi: torch.optim.Optimizer,
        opt_q: torch.optim.Optimizer,
        gamma: float,
        update_actor: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs, act, rew, nobs, done = buf.sample(self.batch_size)
        with torch.no_grad():
            if gamma > 0.0:
                noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                nact = (actor_targ(nobs) + noise).clamp(-1.0, 1.0)
                nq1, nq2 = critic_targ(nobs, nact)
                y = rew + gamma * (1.0 - done) * torch.min(nq1, nq2)
            else:
                y = rew

        q1, q2 = critic(obs, act)
        q_loss = F.smooth_l1_loss(q1, y, beta=1.0) + F.smooth_l1_loss(q2, y, beta=1.0)
        opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_q.step()

        pi_loss_t = torch.zeros((), device=obs.device, dtype=obs.dtype)
        if update_actor:
            pi_act = actor(obs)
            # Mild quadratic penalty guards tanh/softmax against dead saturation at +/-1.
            pi_loss = -critic.q1_only(obs, pi_act).mean() + self.action_reg * pi_act.pow(2).mean()
            opt_pi.zero_grad(set_to_none=True)
            pi_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_pi.step()
            _soft_update(actor_targ, actor, self.tau)
            if gamma > 0.0:
                _soft_update(critic_targ, critic, self.tau)
            pi_loss_t = pi_loss.detach()

        return q_loss.detach(), pi_loss_t

    def train_iteration(self, it: int, total_iters: int, lr_final_frac: float) -> dict[str, float]:
        prog = it / max(total_iters - 1, 1)
        frac = 1.0 - (1.0 - lr_final_frac) * prog
        self._cur_expl_noise = self.expl_noise + (self.expl_noise_final - self.expl_noise) * prog
        for opt in (self.opt_piH, self.opt_QH, self.opt_piL, self.opt_QL):
            for pg in opt.param_groups:
                pg["lr"] = self.lr0 * frac

        stats = self._collect_episode_to_buffer()
        z = lambda: torch.zeros((), device=self.device, dtype=torch.float32)
        qH_acc, piH_acc, qL_acc, piL_acc = z(), z(), z(), z()
        if self.buf_H.size >= self.batch_size:
            for _ in range(self.updates_per_iter):
                self._upd_count += 1
                do_actor = (self._upd_count % self.policy_delay == 0)
                qh, pih = self._td3_update_level(
                    self.buf_H, self.piH, self.piH_targ, self.QH, self.QH_targ,
                    self.opt_piH, self.opt_QH, self.gamma, do_actor,
                )
                ql, pil = self._td3_update_level(
                    self.buf_L, self.piL, self.piL_targ, self.QL, self.QL_targ,
                    self.opt_piL, self.opt_QL, self.gamma_llc, do_actor,
                )
                qH_acc += qh; piH_acc += pih
                qL_acc += ql; piL_acc += pil
            inv_u = 1.0 / float(self.updates_per_iter)
            qH, piH = float(qH_acc.item()) * inv_u, float(piH_acc.item()) * inv_u
            qL, piL = float(qL_acc.item()) * inv_u, float(piL_acc.item()) * inv_u
        else:
            qH = piH = qL = piL = 0.0

        stats.update({"loss_H": piH, "loss_L": piL, "q_loss_H": qH, "q_loss_L": qL})
        return stats
