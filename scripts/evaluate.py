#!/usr/bin/env python3
"""Evaluate all trained HDRL agents & benchmarks and reproduce Figures 2, 3, 4 and the B_max table.

Supports:
  - Multi-seed aggregation (mean +/- std in table + shaded confidence bands in Fig. 3)
  - Retrained HDRL-PPO per sweep configuration for Fig. 4a (d_t), Fig. 4b (N), and Fig. 4c (K)
    via `--train-sweeps` (or automatic loading if `results/runs/sweep_ppo_*` already exist).

Examples:
    python scripts/evaluate.py --train-sweeps
    python scripts/evaluate.py --seeds 1 2 3
    python scripts/evaluate.py --skip-latency --skip-sweeps
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aoi import config
from aoi.agents import StopConfig, create_agent
from aoi.baselines import policy_exhaustive, policy_random, rollout
from aoi.checkpoint import load_checkpoint
from aoi.env import BackComEnv, Params

DEFAULT_RUNS = ["hdrl_ppo", "ppo_ao", "hdrl_sac", "hdrl_td3", "hdrl_a2c"]
LABELS = {
    "hdrl_ppo": "HDRL-PPO (proposed)",
    "ppo_ao": "PPO-AO",
    "hdrl_sac": "HDRL-SAC",
    "hdrl_td3": "HDRL-TD3",
    "hdrl_a2c": "HDRL-A2C",
}
COLORS = {
    "hdrl_ppo": "#d62728",
    "ppo_ao": "#e377c2",
    "hdrl_sac": "#ff7f0e",
    "hdrl_td3": "#2ca02c",
    "hdrl_a2c": "#1f77b4",
}


def eval_policy(params: Params, policy, device: torch.device, E: int = 128, reps: int = 2, seed: int = 100) -> dict:
    # Ensure evaluation always uses exact fixed Pc (not pc_range randomization)
    p_eval = replace(params, pc_range=None)
    outs = []
    for r in range(reps):
        env = BackComEnv(E=E, params=p_eval, seed=seed + r, device=device)
        outs.append(rollout(env, policy))
    return {
        "AoI": float(np.mean([o["AoI"] for o in outs])),
        "AoI_zone": np.mean([o["AoI_zone"] for o in outs], axis=0).tolist(),
        "EH": float(np.mean([o["EH"] for o in outs])),
        "outage": float(np.mean([o["outage"] for o in outs])),
        "succ": float(np.mean([o["succ"] for o in outs])),
        "overflow_total": float(np.sum([o["overflow_total"] for o in outs])),
        "align": float(np.mean([o["align"] for o in outs])),
    }


def aggregate_seed_evals(evals: list[dict]) -> dict:
    """Aggregate evaluation dicts across 1 or more random seeds."""
    aois = [e["AoI"] for e in evals]
    zones = np.asarray([e["AoI_zone"] for e in evals], dtype=np.float64)
    return {
        "n_seeds": len(evals),
        "AoI": float(np.mean(aois)),
        "AoI_std": float(np.std(aois)),
        "AoI_zone": np.mean(zones, axis=0).tolist(),
        "AoI_zone_std": np.std(zones, axis=0).tolist(),
        "EH": float(np.mean([e["EH"] for e in evals])),
        "outage": float(np.mean([e["outage"] for e in evals])),
        "succ": float(np.mean([e["succ"] for e in evals])),
        "overflow_total": float(np.sum([e["overflow_total"] for e in evals])),
        "align": float(np.mean([e["align"] for e in evals])),
    }


def discover_seed_dirs(runs_root: Path, base_name: str, seeds: list[int] | None) -> list[Path]:
    """Find run directories for `base_name` across explicit `--seeds` or auto-discovered `<name>_s*`."""
    dirs: list[Path] = []
    if seeds:
        for s in seeds:
            cand_s = runs_root / f"{base_name}_s{s}"
            if cand_s.exists() and (cand_s / "checkpoint_best.pt").exists():
                dirs.append(cand_s)
        if not dirs and len(seeds) == 1:
            cand = runs_root / base_name
            if cand.exists() and (cand / "checkpoint_best.pt").exists():
                dirs.append(cand)
        return dirs

    # Auto-discover `<base_name>_s*` first; fallback to `<base_name>`
    seeded = sorted(
        d for d in runs_root.glob(f"{base_name}_s*") if d.is_dir() and (d / "checkpoint_best.pt").exists()
    )
    if seeded:
        return seeded
    single = runs_root / base_name
    if single.exists() and (single / "checkpoint_best.pt").exists():
        return [single]
    return []


_COMPAT_IGNORE_KEYS = {"Bmax_r", "Bmax_t", "B0_fixed_r", "B0_fixed_t"}


def _values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, rtol=1e-6, atol=1e-12))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _params_diff(ck_p: Params, target_p: Params) -> list[str]:
    """Return sorted parameter keys that differ between checkpoint and target Params."""
    d_ck = ck_p.to_dict()
    d_tg = target_p.to_dict()
    keys = set(d_ck) | set(d_tg)
    return sorted(
        k
        for k in keys
        if k not in _COMPAT_IGNORE_KEYS and not _values_equal(d_ck.get(k), d_tg.get(k))
    )


def _params_compatible(ck_p: Params, target_p: Params) -> bool:
    """Check whether a saved checkpoint matches the active physical/MDP calibration."""
    return len(_params_diff(ck_p, target_p)) == 0


def _format_diff_keys(keys: list[str], limit: int = 8) -> str:
    if len(keys) <= limit:
        return ", ".join(keys)
    return ", ".join(keys[:limit]) + f" (+{len(keys) - limit} more)"


def ensure_sweep_ppo(
    run_name: str,
    params: Params,
    device: torch.device,
    train_if_missing: bool,
    iters: int,
    n_envs: int = 256,
    seed: int = 3,
    env_seed: int = 11,
    checkpoint_every: int = 0,
):
    """Load or train a dedicated HDRL-PPO checkpoint for a Fig. 4 sweep point.
    Automatically retrains if `train_if_missing` is True and the saved checkpoint
    belongs to an older physical calibration.
    """
    rdir = config.results_dir() / "runs" / run_name
    ck = rdir / "checkpoint_best.pt"
    need_train = not ck.exists()
    if ck.exists():
        ag_loaded, ck_p, _ = load_checkpoint(ck, device=device)
        diffs = _params_diff(ck_p, params)
        if not diffs:
            return ag_loaded
        diff_str = _format_diff_keys(diffs)
        if train_if_missing:
            print(f"  [sweep-retrain] {run_name} differs in [{diff_str}]; retraining...", flush=True)
            need_train = True
        else:
            print(f"  [warn] {run_name} differs in [{diff_str}]; ignoring stale checkpoint.", flush=True)
            return None

    if need_train and train_if_missing:
        print(
            f"  [sweep-train] {run_name} (K={params.K}, N={params.N}, d_t={params.d_t}, "
            f"{f'pc_range={params.pc_range}' if params.pc_range else f'Pc={params.Pc}'}, iters={iters})...",
            flush=True,
        )
        env_s = BackComEnv(E=n_envs, params=params, seed=env_seed, device=device)
        ag_s = create_agent(
            "ppo", env_s, hidden=256, seed=seed, lr=3e-4, lr_llc=1.2e-3,
            epochs=4, minibatch=1024, sep_adv=True, llc_mix=0.25,
        )
        ag_s.train(
            iters=iters,
            run_dir=rdir,
            log_every=max(25, iters // 4),
            save_every=checkpoint_every,
            stop=StopConfig(enabled=True, plateau_patience=120),
        )
        ag_loaded, _, _ = load_checkpoint(ck, device=device)
        return ag_loaded
    return None


def measure_latency_ms(fn, env: BackComEnv, n_warmup: int = 10, n_runs: int = 60) -> float:
    is_cuda = env.device.type == "cuda"
    for _ in range(n_warmup):
        s = env.observe()
        act = fn(env, s)
        env.step(*act)
    if is_cuda:
        torch.cuda.synchronize(env.device)

    ts = []
    for _ in range(n_runs):
        s = env.observe()
        if is_cuda:
            torch.cuda.synchronize(env.device)
        t0 = time.perf_counter()
        act = fn(env, s)
        if is_cuda:
            torch.cuda.synchronize(env.device)
        ts.append((time.perf_counter() - t0) * 1e3)
        env.step(*act)
    return float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Optional list of seeds to aggregate (e.g. --seeds 1 2 3)")
    ap.add_argument("--device", default=config.get("DEVICE", "auto", str))
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument("--skip-bmax", action="store_true")
    ap.add_argument("--train-sweeps", action="store_true",
                    help="Train dedicated HDRL-PPO checkpoints for Fig. 4a (d_t), 4b (N), and 4c (K)")
    ap.add_argument("--train-fig4c", action="store_true",
                    help="Train dedicated HDRL-PPO checkpoints for Fig. 4c (K=4,5,6) only")
    ap.add_argument("--sweep-iters", type=int, default=160)
    ap.add_argument("--sweep-seeds", nargs="+", type=int, default=[3],
                    help="One or more seeds for Fig. 4 sweep checkpoints (default: [3]; single seed stays backward-compatible)")
    ap.add_argument("--env-seed-base", type=int, default=config.get("ENV_SEED", 11, int),
                    help="Base environment seed for multi-seed sweep training (env_seed_base + seed)")
    ap.add_argument("--sweep-pc-range", nargs=2, type=float, default=None, metavar=("PC_MIN", "PC_MAX"),
                    help="BEYOND THE PAPER: Figs. 4a/4b use one PPO per curve, trained with Pc drawn from this "
                         "range, instead of one PPO per Pc value (default)")
    ap.add_argument("--n-envs", type=int, default=config.get("N_ENVS", 256, int))
    ap.add_argument("--tag", default="", help="Optional suffix for output filenames")
    args = ap.parse_args()

    device = config.resolve_device(args.device)
    res = config.results_dir()
    runs_root = res / "runs"
    p0 = config.make_params()
    sfx = f"_{args.tag}" if args.tag else ""
    print(f"Evaluating on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # ---- Load trained checkpoints (single-seed or multi-seed) -----------------
    agent_groups: dict[str, list[tuple]] = {}
    history_groups: dict[str, list[np.ndarray]] = {}
    summaries: dict[str, list[dict]] = {}

    for name in args.agents:
        sdirs = discover_seed_dirs(runs_root, name, args.seeds)
        if not sdirs:
            print(f"  [skip] no checkpoint found for '{name}'")
            continue
        for rdir in sdirs:
            ck = rdir / "checkpoint_best.pt"
            ag, ck_params, t_state = load_checkpoint(ck, device=device)
            diffs = _params_diff(ck_params, p0)
            if diffs:
                print(
                    f"  [warn] '{rdir.name}' was trained with different Params "
                    f"[{_format_diff_keys(diffs)}]; re-run `scripts/run_all.py` to refresh!",
                    flush=True,
                )
            agent_groups.setdefault(name, []).append((ag, p0, rdir.name))
            if (rdir / "history.npz").exists():
                history_groups.setdefault(name, []).append(np.load(rdir / "history.npz")["aoi"])
            if (rdir / "summary.json").exists():
                summaries.setdefault(name, []).append(
                    json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
                )
            else:
                summaries.setdefault(name, []).append(t_state)

    # ---- 1. Main Comparison Table + Fig. 3 (Convergence with std bands) -------
    table = {}
    for name, group in agent_groups.items():
        lbl = LABELS.get(name, name)
        det_evals = [eval_policy(ck_p, ag.policy(deterministic=True), device=device) for ag, ck_p, _ in group]
        sto_evals = [eval_policy(ck_p, ag.policy(deterministic=False), device=device) for ag, ck_p, _ in group]
        table[lbl] = aggregate_seed_evals(det_evals)
        table[lbl + " [stochastic]"] = aggregate_seed_evals(sto_evals)
    table["Random"] = aggregate_seed_evals([eval_policy(p0, policy_random, device=device)])
    table["Exhaustive"] = aggregate_seed_evals([eval_policy(p0, policy_exhaustive, device=device)])

    print(f"\n{'Method':38s} | {'AoI (mean±std)':>14s} | {'r_k':>5s} | {'t_k':>5s} | {'EH (J)':>9s} | {'Outage':>6s} | {'Align':>5s}")
    print("-" * 102)
    for k, v in table.items():
        aoi_str = f"{v['AoI']:6.3f}±{v['AoI_std']:4.2f}" if v["n_seeds"] > 1 else f"{v['AoI']:6.3f}     "
        print(
            f"{k:38s} | {aoi_str:>14s} | {v['AoI_zone'][0]:5.2f} | {v['AoI_zone'][1]:5.2f} | "
            f"{v['EH']:9.2e} | {v['outage']*100:5.1f}% | {v['align']:5.2f}"
        )

    results_path = res / "metrics" / f"results{sfx}.json"
    prev_results: dict = {}
    if (args.skip_bmax or args.skip_latency or args.skip_sweeps) and results_path.exists():
        try:
            prev_results = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  [warn] could not read existing {results_path.name} to preserve skipped sections: {exc}")

    results: dict = {"device": str(device), "table": table, "train": summaries}
    if args.skip_bmax and "bmax_sensitivity" in prev_results:
        results["bmax_sensitivity"] = prev_results["bmax_sensitivity"]
    if args.skip_latency and "latency_ms" in prev_results:
        results["latency_ms"] = prev_results["latency_ms"]
    if args.skip_sweeps:
        for k in ("fig4_sweep_pc_range", "fig4a", "fig4b", "fig4c"):
            if k in prev_results:
                results[k] = prev_results[k]

    # Fig. 3: Convergence across all DRL algorithms + Random + Exhaustive
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for name, h_list in history_groups.items():
        lbl = LABELS.get(name, name)
        c = COLORS.get(name, None)
        min_len = min(len(h) for h in h_list)
        arr = np.stack([h[:min_len] for h in h_list], axis=0)  # (S, L)
        win = min(12, max(1, min_len // 10))
        kernel = np.ones(win) / win
        sm_arr = np.stack([np.convolve(row, kernel, mode="valid") for row in arr], axis=0)
        mean_sm = sm_arr.mean(axis=0)
        std_sm = sm_arr.std(axis=0)
        x = np.linspace(0, 50, min_len)
        x_sm = x[win - 1 :]

        if arr.shape[0] == 1:
            ax.plot(x, arr[0], color=c, alpha=0.18, lw=0.8)
            bi = int(summaries.get(name, [{}])[0].get("best_iter", -1))
            if 0 <= bi < min_len:
                ax.plot(x[bi], float(np.mean(arr[0][max(bi - win + 1, 0) : bi + 1])), "*", color=c, ms=9, mec="k")
        else:
            ax.fill_between(x_sm, mean_sm - std_sm, mean_sm + std_sm, color=c, alpha=0.20)
            lbl = f"{lbl} ({arr.shape[0]} seeds)"
        ax.plot(x_sm, mean_sm, color=c, lw=1.9, label=lbl)

    ax.axhline(table["Random"]["AoI"], color="#9467bd", ls="--", lw=1.4, label="Random")
    ax.axhline(table["Exhaustive"]["AoI"], color="k", ls=":", lw=1.6, label="Exhaustive")
    ax.set_xlabel("Normalized Training Progress (Episodes)")
    ax.set_ylabel("Average Age of Information")
    ax.set_title("Fig. 3: Average AoI Convergence")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "figures" / f"fig3_convergence{sfx}.png", dpi=180)
    plt.close(fig)

    # ---- 2. B_max Sensitivity Experiment (Paper Section IV, p. 5) -------------
    if not args.skip_bmax:
        print("\n[B_max sensitivity — paper Section IV, p. 5]")
        eval_pol = (
            agent_groups["hdrl_ppo"][0][0].policy(deterministic=True)
            if "hdrl_ppo" in agent_groups
            else policy_exhaustive
        )
        pol_name = "HDRL-PPO" if "hdrl_ppo" in agent_groups else "Exhaustive"
        b0_r = p0.B0_frac * 1.75e-3
        b0_t = p0.B0_frac * 1.60e-3
        bmax_rows = []
        for br, bt in [(1.75e-3, 1.60e-3), (3.50e-3, 3.20e-3), (7.00e-3, 6.40e-3)]:
            pb = replace(p0, Bmax_r=br, Bmax_t=bt, B0_fixed_r=b0_r, B0_fixed_t=b0_t)
            m = eval_policy(pb, eval_pol, device=device, E=128, reps=2, seed=200)
            row = {"Bmax_r_mJ": br * 1e3, "Bmax_t_mJ": bt * 1e3, **m}
            bmax_rows.append(row)
            print(
                f"  {pol_name} ({br*1e3:.2f}, {bt*1e3:.2f}) mJ -> "
                f"AoI={m['AoI']:.4f} | outage={m['outage']*100:.2f}% | overflow={m['overflow_total']:.2e}"
            )
        aois = [r["AoI"] for r in bmax_rows]
        max_var = (max(aois) - min(aois)) / min(aois) * 100.0
        print(f"  Max AoI variation: {max_var:.2f}% (paper: 0.69%)")
        results["bmax_sensitivity"] = {"policy": pol_name, "max_variation_pct": max_var, "rows": bmax_rows}
        (res / "metrics" / f"bmax_sensitivity{sfx}.json").write_text(
            json.dumps(results["bmax_sensitivity"], indent=2), encoding="utf-8"
        )

    # ---- 3. Fig. 2: Online Decision Latency (All 7 Methods) -------------------
    if not args.skip_latency:
        print("\n[Fig. 2: Measuring online decision latency for all 7 methods]")
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        lat_dev = torch.device("cpu")

        @torch.no_grad()
        def _online_exhaustive_uncached(e: BackComEnv):
            from aoi.baselines import aligned_phases, beta_grid_pairs
            grid = beta_grid_pairs(e.p, e.device, e.dtype)
            best_sc = -float("inf")
            best_out = None
            for k_id in range(e.p.K):
                kv = torch.full((1,), k_id, device=e.device, dtype=torch.long)
                th = aligned_phases(e, kv)
                for g_i in range(grid.shape[0]):
                    b = grid[g_i : g_i + 1]
                    o = e.outcome(kv, b, th)
                    sc = float((o["psi"].float() * (e.A[0, :, k_id] - 1.0)).sum().item())
                    if sc > best_sc:
                        best_sc = sc
                        best_out = (kv, b, th)
            return best_out

        @torch.no_grad()
        def _online_ppo_ao_uncached(ag_ao, e: BackComEnv, s: torch.Tensor):
            from aoi.baselines import aligned_phases, beta_grid_pairs
            aH, _ = ag_ao.piH.sample(s, deterministic=True)
            kv = torch.argmax(aH[:, : e.p.K], dim=1)
            th = aligned_phases(e, kv)
            grid = beta_grid_pairs(e.p, e.device, e.dtype)
            best_sc = -float("inf")
            best_b = grid[0:1]
            for g_i in range(grid.shape[0]):
                b = grid[g_i : g_i + 1]
                o = e.outcome(kv, b, th)
                sc = float((o["psi"].float() * (e.A[0, :, kv[0]] - 1.0)).sum().item())
                if sc > best_sc:
                    best_sc = sc
                    best_b = b
            return kv, best_b, th

        lat = {}
        sweeps = [("K", [2, 4, 6, 8, 10]), ("N", [16, 32, 64, 96, 128])]
        for sw, vals in sweeps:
            for v in vals:
                p_lat = replace(p0, K=v) if sw == "K" else replace(p0, N=v)
                env_l = BackComEnv(E=1, params=p_lat, seed=0, device=lat_dev)
                ag_ppo = create_agent("ppo", env_l, hidden=256, seed=0)
                ag_a2c = create_agent("a2c", env_l, hidden=256, seed=0)
                ag_sac = create_agent("sac", env_l, hidden=256, seed=0)
                ag_td3 = create_agent("td3", env_l, hidden=256, seed=0)
                ag_ao = create_agent("ppo_ao", env_l, hidden=256, seed=0)

                lat[f"{sw}={v}"] = {
                    "PPO": measure_latency_ms(lambda e, s, a=ag_ppo: a.act_exec(s, True), env_l, n_runs=40),
                    "A2C": measure_latency_ms(lambda e, s, a=ag_a2c: a.act_exec(s, True), env_l, n_runs=40),
                    "SAC": measure_latency_ms(lambda e, s, a=ag_sac: a.act_exec(s, True), env_l, n_runs=40),
                    "TD3": measure_latency_ms(lambda e, s, a=ag_td3: a.act_exec(s, True), env_l, n_runs=40),
                    "PPO_AO": measure_latency_ms(lambda e, s, a=ag_ao: _online_ppo_ao_uncached(a, e, s), env_l, n_runs=20),
                    "Random": measure_latency_ms(lambda e, s: policy_random(e), env_l, n_runs=40),
                    "Exhaustive": measure_latency_ms(lambda e, s: _online_exhaustive_uncached(e), env_l, n_warmup=2, n_runs=10),
                }
        torch.set_num_threads(prev_threads)
        results["latency_ms"] = lat
        fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
        for ax, (sw, vals) in zip(axs, sweeps):
            for m, mk in [
                ("A2C", "s"), ("PPO", "o"), ("PPO_AO", "^"), ("SAC", "D"),
                ("TD3", "v"), ("Random", "P"), ("Exhaustive", "x"),
            ]:
                ax.semilogy(vals, [lat[f"{sw}={v}"][m] for v in vals], marker=mk, ms=4, lw=1.3, label=m)
            ax.set_xlabel("Number of BSN pairs, K" if sw == "K" else "STAR-RIS elements, N")
            ax.grid(alpha=0.3, which="both")
        axs[0].set_ylabel("Median online latency (ms/decision)")
        axs[0].legend(fontsize=7, ncol=2)
        fig.suptitle("Fig. 2: Online Decision Latency Comparison")
        fig.tight_layout()
        fig.savefig(res / "figures" / f"fig2_latency{sfx}.png", dpi=180)
        plt.close(fig)

    # ---- 4. Fig. 4: Performance Sweeps (4a, 4b, 4c) ---------------------------
    if not args.skip_sweeps:
        print("\n[Fig. 4: Running performance sweeps (4a, 4b, 4c)]")
        Pcs = [0.10, 0.14, 0.18, 0.22, 0.26]

        # Figs. 4a/4b: one HDRL-PPO per plotted point, each trained at its own fixed Pc
        # (fallback: Exhaustive). `--sweep-pc-range` switches to a single agent per curve
        # trained with randomized Pc, which is not in the paper.
        sweep_range = tuple(args.sweep_pc_range) if args.sweep_pc_range else None
        sweep_seeds = list(args.sweep_seeds)
        multi_sweep = len(sweep_seeds) > 1

        def load_or_train_sweep_agents(base_name: str, p_train: Params, iters: int, train_flag: bool) -> list:
            agents = []
            for s in sweep_seeds:
                name = f"{base_name}_s{s}" if multi_sweep else base_name
                env_seed = args.env_seed_base + s if multi_sweep else args.env_seed_base
                ag = ensure_sweep_ppo(
                    name, p_train, device=device, train_if_missing=train_flag,
                    iters=iters, n_envs=args.n_envs, seed=s, env_seed=env_seed,
                )
                if ag is not None:
                    agents.append(ag)
            return agents

        def sweep_curve(p_curve: Params) -> tuple[list[dict], bool]:
            """Evaluate one curve over `Pcs`; the bool tells whether every point used a PPO agent."""
            base = f"sweep_ppo_dt{p_curve.d_t:g}_N{p_curve.N}"
            iters = args.sweep_iters + (40 if p_curve.N == 64 else 0)
            rows, all_ppo = [], True
            for P in Pcs:
                p_pt = replace(p_curve, Pc=P, pc_range=None)
                if sweep_range:
                    name, p_train = f"{base}_pcrange", replace(p_curve, pc_range=sweep_range)
                else:
                    name, p_train = f"{base}_Pc{P:.2f}", p_pt
                ags = load_or_train_sweep_agents(name, p_train, iters, args.train_sweeps)
                if ags:
                    ev_list = [
                        eval_policy(p_pt, ag.policy(deterministic=True), device=device, E=128, reps=1, seed=100 + i)
                        for i, ag in enumerate(ags)
                    ]
                    rows.append(aggregate_seed_evals(ev_list))
                else:
                    all_ppo = False
                    rows.append(aggregate_seed_evals([eval_policy(p_pt, policy_exhaustive, device=device, E=128, reps=1)]))
            return rows, all_ppo

        # (d_t=8, N=16) belongs to both figures and shares its checkpoints.
        curves_a = {dt: sweep_curve(replace(p0, d_t=dt)) for dt in [4.0, 8.0, 12.0]}
        f4a = {dt: rows for dt, (rows, _) in curves_a.items()}
        f4a_uses_ppo = all(ok for _, ok in curves_a.values())

        curves_b = {n: sweep_curve(replace(p0, N=n)) for n in [16, 32, 64]}
        f4b = {n: rows for n, (rows, _) in curves_b.items()}
        f4b_uses_ppo = all(ok for _, ok in curves_b.values())

        # Fig. 4c: Exhaustive, HDRL-PPO (per K in 3,4,5,6), and Random
        f4c = {}
        for K_val in [3, 4, 5, 6]:
            pk = replace(p0, K=K_val)
            entry = {
                "Exhaustive": aggregate_seed_evals([eval_policy(pk, policy_exhaustive, device=device, E=128, reps=1)]),
                "Random": aggregate_seed_evals([eval_policy(pk, policy_random, device=device, E=128, reps=1)]),
            }
            if K_val == p0.K and "hdrl_ppo" in agent_groups:
                ags_k = [ag for ag, _, _ in agent_groups["hdrl_ppo"]]
            else:
                k_iters = args.sweep_iters + (20 if K_val >= 4 else 0)
                ags_k = load_or_train_sweep_agents(
                    f"sweep_ppo_K{K_val}",
                    pk,
                    k_iters,
                    args.train_sweeps or args.train_fig4c,
                )
            if ags_k:
                ev_k = [
                    eval_policy(pk, ag.policy(deterministic=True), device=device, E=128, reps=1, seed=100 + i)
                    for i, ag in enumerate(ags_k)
                ]
                entry["PPO"] = aggregate_seed_evals(ev_k)
            f4c[K_val] = entry

        results.update(
            fig4_sweep_pc_range=list(sweep_range) if sweep_range else None,
            fig4_sweep_seeds=sweep_seeds,
            fig4a={"policy": "HDRL-PPO" if f4a_uses_ppo else "Exhaustive", "data": {str(k): v for k, v in f4a.items()}},
            fig4b={"policy": "HDRL-PPO" if f4b_uses_ppo else "Exhaustive", "data": {str(k): v for k, v in f4b.items()}},
            fig4c={str(k): v for k, v in f4c.items()},
        )

        fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.9))
        # (a)
        ax = axs[0]
        ax2 = ax.twinx()
        src_a = "PPO" if f4a_uses_ppo else "Exh"
        for dt, c, mk in zip([4.0, 8.0, 12.0], ["#1f77b4", "#ff7f0e", "#d62728"], ["o", "s", "^"]):
            ys = np.array([r["AoI_zone"][1] for r in f4a[dt]])
            yerrs = np.array([r.get("AoI_zone_std", [0.0, 0.0])[1] for r in f4a[dt]])
            ax.plot(Pcs, ys, color=c, marker=mk, ms=4, label=f"d_t={dt:g}m (AoI t_k)")
            if np.any(yerrs > 0):
                ax.fill_between(Pcs, ys - yerrs, ys + yerrs, color=c, alpha=0.16)
            ax2.plot(Pcs, [r["EH"] for r in f4a[dt]], color=c, ls=":", marker=mk, ms=3.5, alpha=0.8)
        ax.set_xlabel("Transmit power, Pc (W)")
        ax.set_ylabel("Age of information (t_k)")
        ax2.set_ylabel("Average EH per slot (J), dotted")
        ax.set_title(f"(a) AoI & EH vs Pc and d_t [{src_a}]")
        ax.legend(fontsize=6.5)

        # (b)
        ax = axs[1]
        ax2 = ax.twinx()
        src_b = "PPO" if f4b_uses_ppo else "Exh"
        w = 0.0085
        for i, N in enumerate([16, 32, 64]):
            yerrs = [r.get("AoI_std", 0.0) for r in f4b[N]]
            ax.bar(
                np.array(Pcs) + (i - 1) * w,
                [r["AoI"] for r in f4b[N]],
                w,
                yerr=yerrs if any(e > 0 for e in yerrs) else None,
                capsize=2,
                label=f"AoI, N={N}",
            )
        ax2.plot(Pcs, [r["EH"] for r in f4b[16]], "k-o", ms=4, lw=1.4, label="Average EH")
        ax.set_xlabel("Transmit power, Pc (W)")
        ax.set_ylabel("Average AoI")
        ax2.set_ylabel("Average EH (J)")
        ax.set_title(f"(b) AoI & EH vs Pc and N [{src_b}]")
        ax.legend(fontsize=6.5, loc="upper right")

        # (c)
        ax = axs[2]
        Ks = list(f4c.keys())
        x = np.arange(len(Ks))
        has_ppo = all("PPO" in f4c[k] for k in Ks)
        if has_ppo:
            bw = 0.18
            ppo_t_err = [f4c[k]["PPO"].get("AoI_zone_std", [0.0, 0.0])[1] for k in Ks]
            ppo_r_err = [f4c[k]["PPO"].get("AoI_zone_std", [0.0, 0.0])[0] for k in Ks]
            ax.bar(x - 1.5 * bw, [f4c[k]["Exhaustive"]["AoI_zone"][1] for k in Ks], bw, label="Exhaustive - t_k")
            ax.bar(x - 0.5 * bw, [f4c[k]["Exhaustive"]["AoI_zone"][0] for k in Ks], bw, label="Exhaustive - r_k")
            ax.bar(
                x + 0.5 * bw, [f4c[k]["PPO"]["AoI_zone"][1] for k in Ks], bw,
                yerr=ppo_t_err if any(e > 0 for e in ppo_t_err) else None, capsize=2, label="PPO - t_k",
            )
            ax.bar(
                x + 1.5 * bw, [f4c[k]["PPO"]["AoI_zone"][0] for k in Ks], bw,
                yerr=ppo_r_err if any(e > 0 for e in ppo_r_err) else None, capsize=2, label="PPO - r_k",
            )
        else:
            bw = 0.25
            ax.bar(x - 0.5 * bw, [f4c[k]["Exhaustive"]["AoI_zone"][1] for k in Ks], bw, label="Exhaustive - t_k")
            ax.bar(x + 0.5 * bw, [f4c[k]["Exhaustive"]["AoI_zone"][0] for k in Ks], bw, label="Exhaustive - r_k")
        ax.plot(x, [f4c[k]["Random"]["AoI"] for k in Ks], "k-o", ms=4, lw=1.5, label="Random - Overall")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in Ks])
        ax.set_xlabel("Number of BSN pairs, K")
        ax.set_ylabel("Age of information")
        ax.set_title("(c) Zone-wise AoI vs K")
        ax.legend(fontsize=6.2)

        for a in axs:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(res / "figures" / f"fig4_sweeps{sfx}.png", dpi=180)
        plt.close(fig)

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics and figures under {res}")


if __name__ == "__main__":
    main()
