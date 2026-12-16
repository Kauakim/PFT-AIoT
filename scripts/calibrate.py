#!/usr/bin/env python3
"""Verify physical calibration of BackComEnv against the anchors of Haider et al. (IEEE WCL 2026).

Anchors from the text (Section IV) and read from the figures (approximate):
  1. Nominal point (Pc=0.18 W, d_t=8 m, K=3, N=16), Fig. 3: Random ~9.0, Exhaustive ~4.5,
     PPO-AO ~4.7, PPO ~5.2. Fig. 4c: Exhaustive r_k ~4.5, t_k ~4.55 (zones nearly equal).
     Fig. 4b: average EH ~5.9e-6 J at 0.18 W, linear in Pc.
  2. B_max sweep {(1.75,1.60), (3.50,3.20), (7.00,6.40)} mJ, text: AoI 5.0014 / 4.9673 / 4.9907
     (variation 0.69%), active outage ~60%, no battery overflow.
  3. Fig. 4a (PPO, AoI of t_k): d_t=4 m 5.3->2.8, 8 m 8.6->3.6, 12 m 21.8->6.0 over Pc 0.10..0.26;
     EH at 0.26 W: 1.12 / 0.92 / 0.74 e-5 J.
  4. Fig. 4b (PPO, N=16): 8.7, 6.3, 5.1, 4.4, 3.8 over Pc; N=32/64 slightly lower.
  5. Fig. 4c: Exhaustive ~4.5, 4.9, 5.0, 5.2 for K=3..6; Random 9.0 at K=3.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aoi.baselines import policy_exhaustive, policy_random, rollout
from aoi.config import make_params, resolve_device
from aoi.env import BackComEnv


def eval_cfg(params, policy, E=128, seed=100, device=None):
    env = BackComEnv(E=E, params=params, seed=seed, device=device)
    return rollout(env, policy)


def main():
    dev = resolve_device()
    p0 = make_params()
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")
    print(f"Params: Pc={p0.Pc} W, K={p0.K}, N={p0.N}, L={p0.L_bits:.2e}, E_act={p0.E_act:.2e} J, A_max={p0.A_max}")
    t0 = time.perf_counter()

    # 1. Nominal point
    ex = eval_cfg(p0, policy_exhaustive, device=dev)
    rn = eval_cfg(p0, policy_random, device=dev)
    print(f"\n[1] Nominal (Pc={p0.Pc}, d_t={p0.d_t}, K={p0.K}, N={p0.N})  "
          "[paper: Random ~9.0, Exhaustive ~4.5, r~4.5 / t~4.55, EH ~5.9e-6 J, outage ~60%]:")
    print(f"  Exhaustive: AoI={ex['AoI']:.3f} (r={ex['AoI_zone'][0]:.2f}, t={ex['AoI_zone'][1]:.2f}) | EH={ex['EH']:.2e} J | outage={ex['outage']*100:.1f}% | overflow={ex['overflow_total']:.2e}")
    print(f"  Random    : AoI={rn['AoI']:.3f} (r={rn['AoI_zone'][0]:.2f}, t={rn['AoI_zone'][1]:.2f}) | EH={rn['EH']:.2e} J | outage={rn['outage']*100:.1f}% | overflow={rn['overflow_total']:.2e}")

    # 2. B_max sweep with fixed initial energy
    b0_r = p0.B0_frac * 1.75e-3
    b0_t = p0.B0_frac * 1.60e-3
    print("\n[2] B_max sensitivity (fixed initial energy):")
    aois = []
    for br, bt in [(1.75e-3, 1.60e-3), (3.50e-3, 3.20e-3), (7.00e-3, 6.40e-3)]:
        pb = replace(p0, Bmax_r=br, Bmax_t=bt, B0_fixed_r=b0_r, B0_fixed_t=b0_t)
        m = eval_cfg(pb, policy_exhaustive, device=dev)
        aois.append(m["AoI"])
        print(f"  ({br*1e3:.2f}, {bt*1e3:.2f}) mJ -> AoI={m['AoI']:.4f} | outage={m['outage']*100:.2f}% | overflow={m['overflow_total']:.2e}")
    var_pct = (max(aois) - min(aois)) / min(aois) * 100.0
    print(f"  Max AoI variation: {var_pct:.2f}% (paper: 0.69%)")

    # 3. Fig. 4a
    Pcs = [0.10, 0.14, 0.18, 0.22, 0.26]
    print("\n[3] Fig. 4a — AoI_t & EH vs Pc for d_t in {4, 8, 12} m:")
    for dt in [4.0, 8.0, 12.0]:
        vals = [eval_cfg(replace(p0, Pc=P, d_t=dt), policy_exhaustive, E=96, device=dev) for P in Pcs]
        aoi_s = ", ".join(f"{v['AoI_zone'][1]:5.2f}" for v in vals)
        eh_s = ", ".join(f"{v['EH']:.2e}" for v in vals)
        print(f"  d_t={dt:4.1f} m | AoI_t: [{aoi_s}] | EH: [{eh_s}]")

    # 4. Fig. 4b
    print("\n[4] Fig. 4b — Average AoI vs Pc for N in {16, 32, 64}:")
    for N in [16, 32, 64]:
        vals = [eval_cfg(replace(p0, Pc=P, N=N), policy_exhaustive, E=96, device=dev) for P in Pcs]
        aoi_s = ", ".join(f"{v['AoI']:5.2f}" for v in vals)
        print(f"  N={N:2d}       | AoI  : [{aoi_s}]")

    # 5. Fig. 4c
    print("\n[5] Fig. 4c — Zone AoI vs K in {3, 4, 5, 6}:")
    for K in [3, 4, 5, 6]:
        me = eval_cfg(replace(p0, K=K), policy_exhaustive, E=96, device=dev)
        mr = eval_cfg(replace(p0, K=K), policy_random, E=96, device=dev)
        print(f"  K={K} | Ex(r={me['AoI_zone'][0]:.2f}, t={me['AoI_zone'][1]:.2f}, avg={me['AoI']:.2f}) | Rand(avg={mr['AoI']:.2f})")

    print(f"\nCalibration check finished in {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
