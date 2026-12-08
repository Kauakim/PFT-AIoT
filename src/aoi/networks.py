"""
Neural network building blocks and GPU-resident Replay Buffer for HDRL agents
(PPO, A2C, PPO-AO, SAC, TD3).

Network widths match Haider et al. (IEEE WCL 2026), Section III-B:
  - 2 hidden layers of width n_h = 256
  - PPO / A2C / TD3 actors: HLC (27K -> 3K), LLC (25K+4N -> 2N)
      => MACs = n_h * (55K + 6N) + 2 * n_h^2  (197,888 MACs at K=3, N=16, n_h=256)
  - SAC actors: state-dependent mean & log_std heads -> HLC (27K -> 6K), LLC (25K+4N -> 4N)
      => complexity O(n_h * (58K + 8N) + 2 * n_h^2)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.5


def build_mlp(
    in_dim: int,
    out_dim: int,
    hidden: int = 256,
    act: type[nn.Module] = nn.Tanh,
    out_gain: float = 0.01,
) -> nn.Sequential:
    """Two-hidden-layer MLP with orthogonal weight initialization."""
    l1 = nn.Linear(in_dim, hidden)
    l2 = nn.Linear(hidden, hidden)
    l3 = nn.Linear(hidden, out_dim)
    h_gain = math.sqrt(2.0) if act in (nn.ReLU, nn.SiLU, nn.ELU) else 1.0
    for layer, gain in ((l1, h_gain), (l2, h_gain), (l3, out_gain)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(l1, act(), l2, act(), l3)


class DiagGaussianActor(nn.Module):
    """Diagonal Gaussian policy with state-independent log_std (PPO / A2C / PPO-AO)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        log_std_init: float = -0.5,
        log_std_min: float = -2.5,
        log_std_max: float = 0.5,
    ) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, act_dim, hidden=hidden, act=nn.Tanh, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def _clamped_log_std(self) -> torch.Tensor:
        return self.log_std.clamp(self.log_std_min, self.log_std_max)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.net(obs)
        log_std = self._clamped_log_std().expand_as(mu)
        return mu, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        if deterministic:
            act = mu
        else:
            act = mu + std * torch.randn_like(mu)
        logp = self.log_prob(obs, act, mu=mu, log_std=log_std)
        return act, logp

    def log_prob(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mu: torch.Tensor | None = None,
        log_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mu is None or log_std is None:
            mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        return (-0.5 * ((act - mu) / (std + 1e-8)) ** 2 - log_std - 0.9189385332).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        log_std = self._clamped_log_std()
        return (log_std + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum()


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy with state-dependent mean and log_std (SAC)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)
        for layer, gain in (
            (self.l1, math.sqrt(2.0)),
            (self.l2, math.sqrt(2.0)),
            (self.mu_head, 0.01),
            (self.log_std_head, 0.01),
        ):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.log_std_head.bias, -1.2)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.l1(obs))
        h = F.relu(self.l2(h))
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        if deterministic:
            a = torch.tanh(mu)
            logp = torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
            return a, logp
        std = torch.exp(log_std)
        eps = torch.randn_like(mu)
        u = mu + std * eps
        a = torch.tanh(u)
        # Exact tanh-squashed Gaussian log-prob
        logp_u = (-0.5 * eps ** 2 - log_std - 0.9189385332).sum(dim=-1)
        log_det = torch.log((1.0 - a ** 2).clamp(min=1e-6)).sum(dim=-1)
        return a, logp_u - log_det


class DeterministicActor(nn.Module):
    """Deterministic tanh-bounded policy (TD3)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, act_dim, hidden=hidden, act=nn.ReLU, out_gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class ValueCritic(nn.Module):
    """State-value network V(s) for PPO / A2C."""

    def __init__(self, obs_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, 1, hidden=hidden, act=nn.Tanh, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class TwinQCritic(nn.Module):
    """Double Q-networks Q1(s, a), Q2(s, a) for SAC and TD3."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.q1 = build_mlp(obs_dim + act_dim, 1, hidden=hidden, act=nn.ReLU, out_gain=1.0)
        self.q2 = build_mlp(obs_dim + act_dim, 1, hidden=hidden, act=nn.ReLU, out_gain=1.0)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_only(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q1(torch.cat([obs, act], dim=-1)).squeeze(-1)


class GPUReplayBuffer:
    """Pre-allocated circular replay buffer living entirely on GPU/target device.
    Supports vectorized batch insertion of `E` environments per step with zero copies.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((capacity, obs_dim), device=device, dtype=dtype)
        self.act = torch.empty((capacity, act_dim), device=device, dtype=dtype)
        self.rew = torch.empty((capacity,), device=device, dtype=dtype)
        self.next_obs = torch.empty((capacity, obs_dim), device=device, dtype=dtype)
        self.done = torch.empty((capacity,), device=device, dtype=dtype)
        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        n = obs.shape[0]
        if n >= self.capacity:
            self.obs.copy_(obs[-self.capacity :])
            self.act.copy_(act[-self.capacity :])
            self.rew.copy_(rew[-self.capacity :])
            self.next_obs.copy_(next_obs[-self.capacity :])
            self.done.copy_(done[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl].copy_(obs)
            self.act[sl].copy_(act)
            self.rew[sl].copy_(rew)
            self.next_obs[sl].copy_(next_obs)
            self.done[sl].copy_(done)
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.obs[self.ptr :].copy_(obs[:first])
            self.act[self.ptr :].copy_(act[:first])
            self.rew[self.ptr :].copy_(rew[:first])
            self.next_obs[self.ptr :].copy_(next_obs[:first])
            self.done[self.ptr :].copy_(done[:first])
            self.obs[:rem].copy_(obs[first:])
            self.act[:rem].copy_(act[first:])
            self.rew[:rem].copy_(rew[first:])
            self.next_obs[:rem].copy_(next_obs[first:])
            self.done[:rem].copy_(done[first:])

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]
