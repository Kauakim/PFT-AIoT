#!/usr/bin/env python3
"""Train any HDRL agent in PyTorch (CUDA GPU or CPU) with periodic checkpointing & resume.

Examples:
    python scripts/train.py --name hdrl_ppo --algo ppo
    python scripts/train.py --name hdrl_sac --algo sac --iters 120
    python scripts/train.py --name sweep_ppo_N32 --algo ppo --N 32 --pc-range 0.10 0.26
    python scripts/train.py --name hdrl_ppo --algo ppo --iters 250 --resume
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aoi import config
from aoi.agents import SUPPORTED_ALGOS, StopConfig, create_agent
from aoi.checkpoint import load_checkpoint
from aoi.env import BackComEnv


def parse_args() -> argparse.Namespace:
    g = config.get
    ap = argparse.ArgumentParser(description="Train an HDRL agent (GPU-accelerated PyTorch)")
    ap.add_argument("--name", required=True, help="Run name -> outputs saved under results/runs/<name>/")
    ap.add_argument("--algo", choices=list(SUPPORTED_ALGOS), default="ppo")
    ap.add_argument("--device", default=g("DEVICE", "auto", str), help="auto, cuda, or cpu")
    ap.add_argument("--iters", type=int, default=g("ITERS", 140, int))
    ap.add_argument("--seed", type=int, default=g("SEED", 3, int))
    ap.add_argument("--env-seed", type=int, default=g("ENV_SEED", 11, int))
    ap.add_argument("--n-envs", type=int, default=g("N_ENVS", 256, int))
    ap.add_argument("--hidden", type=int, default=g("HIDDEN", 256, int))
    ap.add_argument("--mdp-mode", choices=["faithful", "compact"], default=g("MDP_MODE", "faithful", str))

    # System parameter overrides
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--Pc", type=float, default=None)
    ap.add_argument("--pc-range", nargs=2, type=float, default=None, metavar=("PC_MIN", "PC_MAX"),
                    help="Randomize Pc per parallel env in [PC_MIN, PC_MAX] for sweep generalization")
    ap.add_argument("--d-t", type=float, default=None)

    # On-policy hyperparameters
    ap.add_argument("--lr", type=float, default=g("LR", 3e-4, float))
    ap.add_argument("--lr-llc", type=float, default=g("LR_LLC", 1.2e-3, float))
    ap.add_argument("--lr-final-frac", type=float, default=g("LR_FINAL_FRAC", 0.25, float))
    ap.add_argument("--gamma", type=float, default=g("GAMMA", 0.95, float))
    ap.add_argument("--gamma-llc", type=float, default=None,
                    help="LLC discount factor (default: GAMMA_LLC=0.3 for on-policy, 0.0 for SAC/TD3)")
    ap.add_argument("--gae-lambda", type=float, default=g("GAE_LAMBDA", 0.95, float))
    ap.add_argument("--ppo-epochs", type=int, default=g("PPO_EPOCHS", 4, int))
    ap.add_argument("--minibatch", type=int, default=g("PPO_MINIBATCH", 1024, int))
    ap.add_argument("--clip", type=float, default=g("PPO_CLIP", 0.2, float))
    ap.add_argument("--ent", type=float, default=g("ENTROPY_COEF", 1e-3, float))
    ap.add_argument("--target-kl-llc", type=float, default=g("TARGET_KL_LLC", 0.03, float))
    ap.add_argument("--sep-adv", type=int, default=int(g("SEPARATE_ADV", True, bool)))
    ap.add_argument("--llc-mix", type=float, default=None,
                    help="r_L = mix*r_H + (1-mix)*align (default: LLC_MIX=0.25 on-policy, 0.08 off-policy)")

    # Off-policy hyperparameters (SAC / TD3)
    ap.add_argument("--off-lr", type=float, default=g("OFF_LR", 6e-4, float))
    ap.add_argument("--off-batch", type=int, default=g("OFF_BATCH", 512, int))
    ap.add_argument("--off-buffer", type=int, default=g("OFF_BUFFER_SIZE", 250_000, int))
    ap.add_argument("--off-warmup", type=int, default=g("OFF_WARMUP_STEPS", 2000, int))
    ap.add_argument("--off-updates", type=int, default=g("OFF_UPDATES_PER_ITER", 80, int))
    ap.add_argument("--off-tau", type=float, default=g("OFF_TAU", 0.005, float))

    # Checkpointing & early stopping
    ckpt_default = g("CHECKPOINT_EVERY", g("SAVE_EVERY", 100, int), int)
    ap.add_argument("--resume", action="store_true", help="Resume from results/runs/<name>/checkpoint_last.pt")
    ap.add_argument(
        "--checkpoint-every",
        "--save-every",
        dest="save_every",
        type=int,
        default=ckpt_default,
        help="Save checkpoints to disk every N iterations (0 = save only at end of training)",
    )
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--no-stop", action="store_true", help="Disable early stopping (best weights still restored)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    g = config.get
    device = config.resolve_device(args.device)
    out_dir = config.run_dir(args.name)

    param_overrides: dict = {"mdp_mode": args.mdp_mode}
    if args.K is not None:
        param_overrides["K"] = args.K
    if args.N is not None:
        param_overrides["N"] = args.N
    if args.Pc is not None:
        param_overrides["Pc"] = args.Pc
    if args.pc_range is not None:
        param_overrides["pc_range"] = (float(args.pc_range[0]), float(args.pc_range[1]))
    if args.d_t is not None:
        param_overrides["d_t"] = args.d_t

    p = config.make_params(**param_overrides)
    env = BackComEnv(E=args.n_envs, params=p, seed=args.env_seed, device=device)

    is_on_policy = args.algo in ("ppo", "a2c", "ppo_ao")
    gamma_llc = (
        args.gamma_llc
        if args.gamma_llc is not None
        else (g("GAMMA_LLC", 0.3, float) if is_on_policy else 0.0)
    )
    llc_mix = (
        args.llc_mix
        if args.llc_mix is not None
        else (g("LLC_MIX", 0.25, float) if is_on_policy else 0.08)
    )

    resume_state = None
    last_ckpt = out_dir / "checkpoint_last.pt"
    if args.resume and last_ckpt.exists():
        agent, p, resume_state = load_checkpoint(
            last_ckpt, env=env, device=device, load_optimizers=True, restore_rng=True
        )
    else:
        if is_on_policy:
            agent = create_agent(
                algo=args.algo,
                env=env,
                hidden=args.hidden,
                seed=args.seed,
                lr=args.lr,
                lr_llc=args.lr_llc,
                gamma=args.gamma,
                gamma_llc=gamma_llc,
                gae_lambda=args.gae_lambda,
                epochs=args.ppo_epochs,
                minibatch=args.minibatch,
                clip=args.clip,
                ent_coef=args.ent,
                sep_adv=bool(args.sep_adv),
                llc_mix=llc_mix,
                target_kl_llc=args.target_kl_llc,
            )
        else:
            agent = create_agent(
                algo=args.algo,
                env=env,
                hidden=args.hidden,
                seed=args.seed,
                lr=args.off_lr,
                gamma=args.gamma,
                gamma_llc=gamma_llc,
                tau=args.off_tau,
                batch_size=args.off_batch,
                buffer_size=args.off_buffer,
                warmup_steps=args.off_warmup,
                updates_per_iter=args.off_updates,
                llc_mix=llc_mix,
            )

    stop = StopConfig(
        window=g("STOP_WINDOW", 15, int),
        warmup=g("STOP_WARMUP", 40, int),
        div_tol=g("STOP_DIVERGENCE_TOL", 0.18, float),
        div_patience=g("STOP_DIVERGENCE_PATIENCE", 40, int),
        plateau_patience=g("STOP_PLATEAU_PATIENCE", 180, int),
        min_delta=g("STOP_MIN_DELTA", 0.01, float),
        enabled=not args.no_stop,
    )

    log_mode = "a" if (resume_state is not None) else "w"
    with open(out_dir / "train.log", log_mode, encoding="utf-8") as logf:
        def log(msg: str) -> None:
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        pc_desc = f"{p.pc_range}" if p.pc_range else f"{p.Pc}"
        log(
            f"=== run={args.name} | algo={args.algo} | seed={args.seed} | device={device} ({gpu_name}) | "
            f"E={args.n_envs} | K={p.K} N={p.N} d_t={p.d_t} Pc={pc_desc} | s_dim={env.s_dim} l_dim={env.l_dim} ==="
        )
        t0 = time.perf_counter()
        out = agent.train(
            iters=args.iters,
            run_dir=out_dir,
            log_every=args.log_every,
            save_every=args.save_every,
            stop=stop,
            lr_final_frac=args.lr_final_frac,
            resume_state=resume_state,
            log_fn=log,
        )
        log(
            f"=== finished iter={out['last_iter']} ({out['reason']}) | "
            f"best_smooth_AoI={out['best_smooth']:.3f}@{out['best_iter']} | "
            f"elapsed={time.perf_counter() - t0:.1f}s | saved in {out_dir} ==="
        )


if __name__ == "__main__":
    main()
