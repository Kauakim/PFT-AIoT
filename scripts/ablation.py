#!/usr/bin/env python3
"""Ablation study isolating the contribution of each technical component in HDRL-PPO:
  1. Proposed Full       : faithful MDP (27K / 25K+4N) + separate LLC critic/advantage + dense phase mix
  2. Joint Ratio/Critic  : faithful MDP + shared critic & joint ratio (`sep_adv=False`)
  3. No Dense Phase Mix  : faithful MDP + separate critic but pure global reward (`llc_mix=1.0`)
  4. Compact Legacy MDP  : compact state (10K / 4N+6) + separate LLC critic/advantage

Outputs:
  - Checkpoints in `results/runs/ablation_<variant>/`
  - Metrics table in `results/metrics/ablation.json`
  - Convergence & bar comparison plot in `results/figures/fig5_ablation.png`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aoi import config
from aoi.agents import StopConfig, create_agent
from aoi.baselines import rollout
from aoi.env import BackComEnv

VARIANTS = [
    ("ablation_full",       "Proposed Full (27K + SepAdv + Mix)", {"mdp_mode": "faithful", "sep_adv": True,  "llc_mix": 0.25}),
    ("ablation_joint_adv",  "w/o Separate LLC Adv (sep_adv=0)",   {"mdp_mode": "faithful", "sep_adv": False, "llc_mix": 0.25}),
    ("ablation_no_mix",     "w/o Dense Phase Mix (llc_mix=1.0)",  {"mdp_mode": "faithful", "sep_adv": True,  "llc_mix": 1.00}),
    ("ablation_compact",    "Compact State Legacy (10K / 4N+6)",  {"mdp_mode": "compact",  "sep_adv": True,  "llc_mix": 0.25}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HDRL-PPO ablation study")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--n-envs", type=int, default=config.get("N_ENVS", 256, int))
    ap.add_argument("--seeds", nargs="+", type=int, default=[3])
    ap.add_argument("--env-seed-base", type=int, default=config.get("ENV_SEED", 11, int))
    ap.add_argument("--device", default=config.get("DEVICE", "auto", str))
    args = ap.parse_args()

    device = config.resolve_device(args.device)
    res = config.results_dir()
    print(f"Running HDRL-PPO ablation on device={device} | iters={args.iters} | E={args.n_envs} | seeds={args.seeds}")

    summary_table = {}
    curves = {}

    for key, label, cfg in VARIANTS:
        seed_evals = []
        seed_hists = []
        for s in args.seeds:
            rname = f"{key}_s{s}" if len(args.seeds) > 1 else key
            rdir = config.run_dir(rname)
            p = config.make_params(mdp_mode=cfg["mdp_mode"])
            env = BackComEnv(E=args.n_envs, params=p, seed=args.env_seed_base + s, device=device)
            ag = create_agent(
                "ppo",
                env,
                hidden=256,
                seed=s,
                lr=3e-4,
                lr_llc=1.2e-3,
                epochs=4,
                minibatch=1024,
                sep_adv=cfg["sep_adv"],
                llc_mix=cfg["llc_mix"],
            )
            print(f"\n--- Training {label} [seed={s}] ---")
            out = ag.train(
                iters=args.iters,
                run_dir=rdir,
                log_every=max(20, args.iters // 4),
                save_every=0,
                stop=StopConfig(enabled=True, plateau_patience=120),
            )
            seed_hists.append(out["hist"])

            eval_env = BackComEnv(E=128, params=p, seed=500 + s, device=device)
            ev = rollout(eval_env, ag.policy(deterministic=True))
            seed_evals.append(ev)

        aois = [e["AoI"] for e in seed_evals]
        summary_table[label] = {
            "n_seeds": len(args.seeds),
            "AoI": float(np.mean(aois)),
            "AoI_std": float(np.std(aois)),
            "AoI_zone": np.mean([e["AoI_zone"] for e in seed_evals], axis=0).tolist(),
            "align": float(np.mean([e["align"] for e in seed_evals])),
            "outage": float(np.mean([e["outage"] for e in seed_evals])),
            "EH": float(np.mean([e["EH"] for e in seed_evals])),
        }
        min_l = min(len(h) for h in seed_hists)
        curves[label] = np.stack([h[:min_l] for h in seed_hists], axis=0)

    print(f"\n{'Ablation Variant':38s} | {'AoI':>12s} | {'r_k':>5s} | {'t_k':>5s} | {'Align':>5s} | {'Outage':>6s}")
    print("-" * 86)
    for lbl, v in summary_table.items():
        aoi_s = f"{v['AoI']:5.3f}±{v['AoI_std']:4.2f}" if v["n_seeds"] > 1 else f"{v['AoI']:6.3f}    "
        print(
            f"{lbl:38s} | {aoi_s:>12s} | {v['AoI_zone'][0]:5.2f} | {v['AoI_zone'][1]:5.2f} | "
            f"{v['align']:5.2f} | {v['outage']*100:5.1f}%"
        )

    (res / "metrics" / "ablation.json").write_text(json.dumps(summary_table, indent=2), encoding="utf-8")

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax = axs[0]
    for lbl, arr in curves.items():
        win = min(10, max(1, arr.shape[1] // 10))
        sm = np.stack([np.convolve(r, np.ones(win) / win, mode="valid") for r in arr], axis=0)
        m, sd = sm.mean(0), sm.std(0)
        xs = np.arange(win - 1, arr.shape[1])
        ax.plot(xs, m, lw=1.8, label=lbl)
        if arr.shape[0] > 1:
            ax.fill_between(xs, m - sd, m + sd, alpha=0.2)
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Average AoI")
    ax.set_title("(a) Ablation Convergence")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axs[1]
    names = list(summary_table.keys())
    short = ["Proposed Full", "w/o Sep. Adv", "w/o Dense Mix", "Compact 10K"]
    vals = [summary_table[k]["AoI"] for k in names]
    errs = [summary_table[k]["AoI_std"] for k in names]
    bars = ax.bar(np.arange(len(names)), vals, yerr=errs if len(args.seeds) > 1 else None, capsize=4,
                  color=["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.88)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(short, rotation=12, fontsize=8)
    ax.set_ylabel("Final Evaluated AoI")
    ax.set_title("(b) Final AoI by Variant")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(res / "figures" / "fig5_ablation.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved ablation metrics and figure under {res}")


if __name__ == "__main__":
    main()
