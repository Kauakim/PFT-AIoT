"""Unified factory for all HDRL agents: ppo, a2c, ppo_ao, sac, td3."""
from __future__ import annotations

from typing import Any

from ..env import BackComEnv
from .base import BaseHDRLAgent, StopConfig
from .off_policy import HDRLSACAgent, HDRLTD3Agent
from .on_policy import OnPolicyHDRLAgent

SUPPORTED_ALGOS = ("ppo", "a2c", "ppo_ao", "sac", "td3")


def create_agent(algo: str, env: BackComEnv, **kwargs: Any) -> BaseHDRLAgent:
    algo = algo.lower()
    if algo in ("ppo", "a2c", "ppo_ao"):
        return OnPolicyHDRLAgent(env=env, algo=algo, **kwargs)
    if algo == "sac":
        return HDRLSACAgent(env=env, **kwargs)
    if algo == "td3":
        return HDRLTD3Agent(env=env, **kwargs)
    raise ValueError(f"Unknown algo '{algo}'. Supported: {SUPPORTED_ALGOS}")


__all__ = [
    "BaseHDRLAgent",
    "HDRLSACAgent",
    "HDRLTD3Agent",
    "OnPolicyHDRLAgent",
    "SUPPORTED_ALGOS",
    "StopConfig",
    "create_agent",
]
