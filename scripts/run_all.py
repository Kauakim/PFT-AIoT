#!/usr/bin/env python3
"""Run the complete GPU-accelerated paper replication pipeline:
  1. Train PPO-AO, HDRL-PPO, HDRL-A2C, HDRL-SAC, HDRL-TD3 (for 1 or multiple `--seeds`)
  2. Train dedicated HDRL-PPO sweep checkpoints for Fig. 4a (d_t), Fig. 4b (N), and Fig. 4c (K)
  3. Evaluate all 7 methods, generate Figures 2, 3, 4 and B_max sensitivity table
  4. Optionally run the HDRL-PPO ablation study (`--with-ablation`).

Examples:
    python scripts/run_all.py                        # Full 1-seed paper replication + Fig. 4 PPO sweeps
    python scripts/run_all.py --seeds 1 2 3          # Multi-seed confidence bands + Fig. 4 PPO sweeps
    python scripts/run_all.py --skip-sweep-train     # Fast nominal comparison only (Fig. 2 & Fig. 3)
    python scripts/run_all.py --with-ablation        # Also run scripts/ablation.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aoi import config


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[3],
                    help="One or more random seeds (e.g. --seeds 3 or --seeds 1 2 3)")
    ap.add_argument("--env-seed-base", type=int, default=config.get("ENV_SEED", 11, int),
                    help="Base environment seed; multi-seed runs use env_seed_base + seed for independent realizations")
    ap.add_argument("--sweep-seeds", nargs="+", type=int, default=[3],
                    help="Random seeds for Fig. 4 sweep checkpoints (default: [3]; e.g. --sweep-seeds 1 2 3)")
    ap.add_argument("--iters-ppo", type=int, default=160)
    ap.add_argument("--iters-ao", type=int, default=65)
    ap.add_argument("--iters-a2c", type=int, default=140)
    ap.add_argument("--iters-off", type=int, default=120)
    ap.add_argument("--sweep-iters", type=int, default=160)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--skip-sweep-train", action="store_true",
                    help="Skip retraining HDRL-PPO per Fig. 4 sweep point (uses Exhaustive fallback)")
    ap.add_argument("--with-ablation", action="store_true",
                    help="Also run scripts/ablation.py at the end")
    ap.add_argument("--ablation-seeds", nargs="+", type=int, default=[3],
                    help="Seeds passed to scripts/ablation.py when --with-ablation is set")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    py = sys.executable
    multi = len(args.seeds) > 1

    for seed in args.seeds:
        sfx = f"_s{seed}" if multi else ""
        env_seed = args.env_seed_base + seed if multi else args.env_seed_base
        common = [
            "--device", args.device,
            "--n-envs", str(args.n_envs),
            "--seed", str(seed),
            "--env-seed", str(env_seed),
            "--checkpoint-every", str(args.checkpoint_every),
        ]

        run_cmd([py, "scripts/train.py", "--name", f"ppo_ao{sfx}",   "--algo", "ppo_ao", "--iters", str(args.iters_ao),  "--sep-adv", "0", "--lr-final-frac", "1.0", *common])
        run_cmd([py, "scripts/train.py", "--name", f"hdrl_ppo{sfx}", "--algo", "ppo",    "--iters", str(args.iters_ppo), *common])
        run_cmd([py, "scripts/train.py", "--name", f"hdrl_a2c{sfx}", "--algo", "a2c",    "--iters", str(args.iters_a2c), *common])
        run_cmd([py, "scripts/train.py", "--name", f"hdrl_sac{sfx}", "--algo", "sac",    "--iters", str(args.iters_off), *common])
        run_cmd([py, "scripts/train.py", "--name", f"hdrl_td3{sfx}", "--algo", "td3",    "--iters", str(args.iters_off), *common])

    eval_cmd = [
        py, "scripts/evaluate.py",
        "--device", args.device,
        "--n-envs", str(args.n_envs),
        "--sweep-iters", str(args.sweep_iters),
        "--sweep-seeds", *[str(s) for s in args.sweep_seeds],
        "--env-seed-base", str(args.env_seed_base),
        "--seeds", *[str(s) for s in args.seeds],
    ]
    if not args.skip_sweep_train:
        eval_cmd.append("--train-sweeps")
    run_cmd(eval_cmd)

    if args.with_ablation:
        run_cmd([
            py, "scripts/ablation.py",
            "--device", args.device,
            "--n-envs", str(args.n_envs),
            "--seeds", *[str(s) for s in args.ablation_seeds],
            "--env-seed-base", str(args.env_seed_base),
        ])


if __name__ == "__main__":
    main()
