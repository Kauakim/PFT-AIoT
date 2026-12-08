"""
GPU-accelerated On-Policy HDRL agents in PyTorch:
  - HDRL-PPO (`algo='ppo'`, `mode='hdrl'`)   : proposed method
  - HDRL-A2C (`algo='a2c'`, `mode='hdrl'`)   : Advantage Actor-Critic benchmark
  - PPO-AO   (`algo='ppo_ao'`, `mode='ao'`)  : PPO pair scheduling + model-based beta/phase AO

Supports both:
  - `sep_adv=True` (default): independent clipped ratios + short-horizon LLC critic with
    fixed reward mixing r_L = llc_mix * r_H + (1 - llc_mix) * align_score + optional KL guard
  - `sep_adv=False`: joint factorized policy ratio with shared advantage (ablation mode)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from ..baselines import best_beta
from ..env import BackComEnv
from ..networks import DiagGaussianActor, ValueCritic
from .base import BaseHDRLAgent


class OnPolicyHDRLAgent(BaseHDRLAgent):
    """Unified PyTorch implementation of HDRL-PPO, HDRL-A2C, and PPO-AO."""

    def __init__(
        self,
        env: BackComEnv,
        algo: str = "ppo",
        hidden: int = 256,
        seed: int = 0,
        lr: float = 3e-4,
        lr_llc: float | None = 1.2e-3,
        gamma: float = 0.95,
        gamma_llc: float = 0.3,
        gae_lambda: float = 0.95,
        epochs: int = 4,
        minibatch: int = 2048,
        clip: float = 0.2,
        ent_coef: float = 1e-3,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        sep_adv: bool = True,
        llc_mix: float = 0.25,
        target_kl_llc: float = 0.03,
        log_std_H: float = -0.5,
        log_std_L: float = -1.0,
        log_std_min: float = -2.5,
        T: int | None = None,
    ) -> None:
        super().__init__(env=env, seed=seed)
        if algo not in ("ppo", "a2c", "ppo_ao"):
            raise ValueError(f"Unsupported on-policy algo: {algo}")

        self.algo = algo
        self.mode = "ao" if algo == "ppo_ao" else "hdrl"
        self.hidden = int(hidden)
        self.lr0 = float(lr)
        self.lr_llc0 = float(lr_llc if lr_llc is not None else lr)
        self.gamma = float(gamma)
        self.gamma_llc = float(gamma_llc)
        self.gae_lambda = float(gae_lambda)
        self.epochs = 1 if algo == "a2c" else int(epochs)
        self.minibatch = int(minibatch)
        self.clip = None if algo == "a2c" else float(clip)
        self.ent_coef = float(ent_coef)
        self.vf_coef = float(vf_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.sep_adv = bool(sep_adv) and (self.mode == "hdrl")
        self.llc_mix = float(llc_mix)
        self.target_kl_llc = float(target_kl_llc)
        self.log_std_H0 = float(log_std_H)
        self.log_std_L0 = float(log_std_L)
        self.log_std_min = float(log_std_min)
        self.T = int(T or self.p.T)

        K, N = self.p.K, self.p.N
        self.hdim = 3 * K if self.mode == "hdrl" else K

        # Networks on target device (CUDA / CPU)
        self.piH = DiagGaussianActor(
            env.s_dim, self.hdim, hidden=self.hidden, log_std_init=self.log_std_H0, log_std_min=self.log_std_min
        ).to(self.device)
        self.VH = ValueCritic(env.s_dim, hidden=self.hidden).to(self.device)

        self.opt_H = torch.optim.Adam(
            list(self.piH.parameters()) + list(self.VH.parameters()), lr=self.lr0, eps=1e-5
        )

        self.piL: DiagGaussianActor | None = None
        self.VL: ValueCritic | None = None
        self.opt_L: torch.optim.Optimizer | None = None

        if self.mode == "hdrl":
            self.piL = DiagGaussianActor(
                env.l_dim, 2 * N, hidden=self.hidden, log_std_init=self.log_std_L0, log_std_min=self.log_std_min
            ).to(self.device)
            llc_params = list(self.piL.parameters())
            if self.sep_adv:
                self.VL = ValueCritic(env.l_dim, hidden=self.hidden).to(self.device)
                llc_params += list(self.VL.parameters())
            self.opt_L = torch.optim.Adam(llc_params, lr=self.lr_llc0, eps=1e-5)

    # ---- checkpointing hooks --------------------------------------------------
    def get_config(self) -> dict[str, Any]:
        return {
            "hidden": self.hidden,
            "seed": self.seed,
            "lr": self.lr0,
            "lr_llc": self.lr_llc0,
            "gamma": self.gamma,
            "gamma_llc": self.gamma_llc,
            "gae_lambda": self.gae_lambda,
            "epochs": self.epochs,
            "minibatch": self.minibatch,
            "clip": 0.2 if self.clip is None else self.clip,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "sep_adv": self.sep_adv,
            "llc_mix": self.llc_mix,
            "target_kl_llc": self.target_kl_llc,
            "log_std_H": self.log_std_H0,
            "log_std_L": self.log_std_L0,
            "log_std_min": self.log_std_min,
            "T": self.T,
        }

    def model_state_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"piH": self.piH.state_dict(), "VH": self.VH.state_dict()}
        if self.piL is not None:
            d["piL"] = self.piL.state_dict()
        if self.VL is not None:
            d["VL"] = self.VL.state_dict()
        return d

    def load_model_state_dict(self, state: dict[str, Any]) -> None:
        self.piH.load_state_dict(state["piH"])
        self.VH.load_state_dict(state["VH"])
        if self.piL is not None and "piL" in state:
            self.piL.load_state_dict(state["piL"])
        if self.VL is not None and "VL" in state:
            self.VL.load_state_dict(state["VL"])

    def optim_state_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"opt_H": self.opt_H.state_dict()}
        if self.opt_L is not None:
            d["opt_L"] = self.opt_L.state_dict()
        return d

    def load_optim_state_dict(self, state: dict[str, Any]) -> None:
        self.opt_H.load_state_dict(state["opt_H"])
        if self.opt_L is not None and "opt_L" in state:
            self.opt_L.load_state_dict(state["opt_L"])

    # ---- action decoding ------------------------------------------------------
    def _decode_hlc(self, aH: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p, K = self.p, self.p.K
        k = torch.argmax(aH[:, :K], dim=1)  # (E,)
        sig = torch.sigmoid(aH[:, K:])      # (E, 2K)
        beta_all = p.beta_min + (p.beta_max - p.beta_min) * sig
        idx = torch.arange(aH.shape[0], device=aH.device)
        beta = torch.stack([beta_all[idx, k], beta_all[idx, K + k]], dim=1)  # (E, 2)
        return k, beta, beta_all

    def _decode_llc(self, aL: torch.Tensor) -> torch.Tensor:
        return torch.remainder(aL, 2.0 * math.pi).view(-1, 2, self.p.N)

    @torch.inference_mode()
    def act_exec(
        self, s: torch.Tensor, deterministic: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aH, _ = self.piH.sample(s, deterministic=deterministic)
        if self.mode == "hdrl":
            assert self.piL is not None
            k, beta, beta_all = self._decode_hlc(aH)
            oL = self.env.llc_obs(k, beta, beta_all=beta_all)
            aL, _ = self.piL.sample(oL, deterministic=deterministic)
            theta = self._decode_llc(aL)
            return k, beta, theta
        k = torch.argmax(aH[:, : self.p.K], dim=1)
        beta, theta, _ = best_beta(self.env, k)
        return k, beta, theta

    # ---- GAE & GPU rollout collection -----------------------------------------
    @staticmethod
    def _compute_gae(
        rew: torch.Tensor,
        val: torch.Tensor,
        last_v: torch.Tensor,
        gamma: float,
        lam: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = rew.shape[0]
        adv = torch.empty_like(rew)
        gae = torch.zeros_like(last_v)
        for t in range(T - 1, -1, -1):
            nv = last_v if t == T - 1 else val[t + 1]
            delta = rew[t] + gamma * nv - val[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        return adv, adv + val

    @torch.inference_mode()
    def _collect(self) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        env = self.env
        T, E = self.T, env.E
        dev, dt = self.device, env.dtype

        s_buf = torch.empty((T, E, env.s_dim), device=dev, dtype=dt)
        aH_buf = torch.empty((T, E, self.hdim), device=dev, dtype=dt)
        lpH_buf = torch.empty((T, E), device=dev, dtype=dt)
        vH_buf = torch.empty((T, E), device=dev, dtype=dt)
        rH_buf = torch.empty((T, E), device=dev, dtype=dt)

        if self.mode == "hdrl":
            oL_buf = torch.empty((T, E, env.l_dim), device=dev, dtype=dt)
            aL_buf = torch.empty((T, E, 2 * self.p.N), device=dev, dtype=dt)
            lpL_buf = torch.empty((T, E), device=dev, dtype=dt)
            rL_buf = torch.empty((T, E), device=dev, dtype=dt)
            vL_buf = torch.empty((T, E), device=dev, dtype=dt) if self.sep_adv else None

        z = lambda: torch.zeros((), device=dev, dtype=dt)
        aoi_sum, aoi_r_sum, aoi_t_sum = z(), z(), z()
        eh_sum, out_sum, succ_sum, align_sum, ovf_sum = z(), z(), z(), z(), z()

        s = env.reset()
        for t in range(T):
            s_buf[t] = s
            aH, lpH = self.piH.sample(s, deterministic=False)
            vH = self.VH(s)
            aH_buf[t] = aH
            lpH_buf[t] = lpH
            vH_buf[t] = vH

            if self.mode == "hdrl":
                assert self.piL is not None
                k, beta, beta_all = self._decode_hlc(aH)
                oL = env.llc_obs(k, beta, beta_all=beta_all)
                aL, lpL = self.piL.sample(oL, deterministic=False)
                theta = self._decode_llc(aL)
                oL_buf[t] = oL
                aL_buf[t] = aL
                lpL_buf[t] = lpL
                if self.sep_adv and self.VL is not None and vL_buf is not None:
                    vL_buf[t] = self.VL(oL)
            else:
                k = torch.argmax(aH[:, : self.p.K], dim=1)
                beta, theta, _ = best_beta(env, k)

            s_next, rH, info = env.step(k, beta, theta)
            rH_buf[t] = rH
            if self.mode == "hdrl":
                rL_buf[t] = self.llc_mix * rH + (1.0 - self.llc_mix) * info["align"]

            aoi_sum += info["A_mean"].mean()
            aoi_r_sum += info["A_r"].mean()
            aoi_t_sum += info["A_t"].mean()
            eh_sum += info["Eh"].mean()
            out_sum += info["outage"].mean()
            succ_sum += info["succ"].mean()
            align_sum += info["align"].mean()
            ovf_sum += info["overflow"].sum()
            s = s_next

        last_vH = self.VH(s)
        advH, retH = self._compute_gae(rH_buf, vH_buf, last_vH, self.gamma, self.gae_lambda)

        N_tot = T * E
        batch: dict[str, torch.Tensor] = {
            "s": s_buf.reshape(N_tot, env.s_dim),
            "aH": aH_buf.reshape(N_tot, self.hdim),
            "lpH": lpH_buf.reshape(N_tot),
            "advH": advH.reshape(N_tot),
            "retH": retH.reshape(N_tot),
        }
        if self.mode == "hdrl":
            batch["oL"] = oL_buf.reshape(N_tot, env.l_dim)
            batch["aL"] = aL_buf.reshape(N_tot, 2 * self.p.N)
            batch["lpL"] = lpL_buf.reshape(N_tot)
            if self.sep_adv and vL_buf is not None:
                advL, retL = self._compute_gae(rL_buf, vL_buf, vL_buf[-1], self.gamma_llc, self.gae_lambda)
                batch["advL"] = advL.reshape(N_tot)
                batch["retL"] = retL.reshape(N_tot)

        stats = {
            "aoi": float(aoi_sum.item()) / T,
            "aoi_r": float(aoi_r_sum.item()) / T,
            "aoi_t": float(aoi_t_sum.item()) / T,
            "eh": float(eh_sum.item()) / T,
            "outage": float(out_sum.item()) / T,
            "succ": float(succ_sum.item()) / T,
            "align": float(align_sum.item()) / T,
            "overflow": float(ovf_sum.item()),
            "reward": float(rH_buf.mean().item()),
        }
        return batch, stats

    # ---- PPO / A2C update -----------------------------------------------------
    def _policy_loss(self, ratio: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
        if self.clip is None:
            return -(ratio * adv).mean()
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv
        return -torch.min(surr1, surr2).mean()

    def _set_lr(self, frac: float) -> None:
        for pg in self.opt_H.param_groups:
            pg["lr"] = self.lr0 * frac
        if self.opt_L is not None:
            for pg in self.opt_L.param_groups:
                pg["lr"] = self.lr_llc0 * frac

    def train_iteration(self, it: int, total_iters: int, lr_final_frac: float) -> dict[str, float]:
        frac = 1.0 - (1.0 - lr_final_frac) * it / max(total_iters - 1, 1)
        self._set_lr(frac)

        d, stats = self._collect()
        n = d["advH"].shape[0]
        advH = (d["advH"] - d["advH"].mean()) / (d["advH"].std() + 1e-8)
        advL = None
        if self.sep_adv:
            advL = (d["advL"] - d["advL"].mean()) / (d["advL"].std() + 1e-8)

        z = lambda: torch.zeros((), device=self.device, dtype=torch.float32)
        kl_H_acc, kl_L_acc, loss_H_acc, loss_L_acc = z(), z(), z(), z()
        n_H_steps = 0
        n_L_steps = 0
        stop_L = False
        inv_2N = 1.0 / float(2 * self.p.N)

        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            ep_kl_L_acc = z()
            ep_L_steps = 0
            for start in range(0, n, self.minibatch):
                j = perm[start : start + self.minibatch]

                # ---- HLC update (or joint when sep_adv=False) ----
                lpH = self.piH.log_prob(d["s"][j], d["aH"][j])
                vH = self.VH(d["s"][j])
                v_loss_H = 0.5 * ((vH - d["retH"][j]) ** 2).mean()

                if self.mode == "hdrl" and not self.sep_adv:
                    assert self.piL is not None and self.opt_L is not None
                    lpL = self.piL.log_prob(d["oL"][j], d["aL"][j])
                    log_ratio = (lpH + lpL - d["lpH"][j] - d["lpL"][j]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    pi_loss = self._policy_loss(ratio, advH[j])
                    ent = self.piH.entropy() + self.piL.entropy()
                    loss = pi_loss + self.vf_coef * v_loss_H - self.ent_coef * ent

                    self.opt_H.zero_grad(set_to_none=True)
                    self.opt_L.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.piH.parameters()) + list(self.VH.parameters()), self.max_grad_norm
                    )
                    nn.utils.clip_grad_norm_(self.piL.parameters(), self.max_grad_norm)
                    self.opt_H.step()
                    self.opt_L.step()
                    loss_H_acc += loss.detach()
                    kl_H_acc += (d["lpH"][j] - lpH.detach()).mean()
                    kl_L_acc += (d["lpL"][j] - lpL.detach()).mean() * inv_2N
                    n_H_steps += 1
                    n_L_steps += 1
                    continue

                # Independent HLC step
                log_ratio_H = (lpH - d["lpH"][j]).clamp(-10.0, 10.0)
                ratio_H = torch.exp(log_ratio_H)
                pi_loss_H = self._policy_loss(ratio_H, advH[j])
                loss_H = pi_loss_H + self.vf_coef * v_loss_H - self.ent_coef * self.piH.entropy()

                self.opt_H.zero_grad(set_to_none=True)
                loss_H.backward()
                nn.utils.clip_grad_norm_(
                    list(self.piH.parameters()) + list(self.VH.parameters()), self.max_grad_norm
                )
                self.opt_H.step()
                loss_H_acc += loss_H.detach()
                kl_H_acc += (d["lpH"][j] - lpH.detach()).mean()
                n_H_steps += 1

                # Independent LLC step (when mode=='hdrl' and sep_adv=True)
                if self.sep_adv and not stop_L:
                    assert self.piL is not None and self.VL is not None and self.opt_L is not None and advL is not None
                    lpL = self.piL.log_prob(d["oL"][j], d["aL"][j])
                    log_ratio_L = (lpL - d["lpL"][j]).clamp(-10.0, 10.0)
                    ratio_L = torch.exp(log_ratio_L)
                    pi_loss_L = self._policy_loss(ratio_L, advL[j])
                    vL = self.VL(d["oL"][j])
                    v_loss_L = 0.5 * ((vL - d["retL"][j]) ** 2).mean()
                    loss_L = pi_loss_L + self.vf_coef * v_loss_L - self.ent_coef * self.piL.entropy()

                    self.opt_L.zero_grad(set_to_none=True)
                    loss_L.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.piL.parameters()) + list(self.VL.parameters()), self.max_grad_norm
                    )
                    self.opt_L.step()
                    kl_l_t = (d["lpL"][j] - lpL.detach()).mean() * inv_2N
                    ep_kl_L_acc += kl_l_t
                    kl_L_acc += kl_l_t
                    loss_L_acc += loss_L.detach()
                    ep_L_steps += 1
                    n_L_steps += 1

            if self.sep_adv and self.target_kl_llc > 0.0 and ep_L_steps > 0:
                if abs(float(ep_kl_L_acc.item()) / ep_L_steps) > self.target_kl_llc:
                    stop_L = True

        stats["loss_H"] = float(loss_H_acc.item()) / max(n_H_steps, 1)
        stats["loss_L"] = float(loss_L_acc.item()) / max(n_L_steps, 1)
        stats["kl_H"] = float(kl_H_acc.item()) / max(n_H_steps, 1)
        stats["kl_L"] = float(kl_L_acc.item()) / max(n_L_steps, 1)
        stats["std_H"] = float(torch.exp(self.piH._clamped_log_std()).mean().item())
        stats["std_L"] = (
            float(torch.exp(self.piL._clamped_log_std()).mean().item()) if self.piL is not None else 0.0
        )
        return stats
