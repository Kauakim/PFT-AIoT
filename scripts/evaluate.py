#!/usr/bin/env python3
"""Evaluate trained agents + benchmarks and produce tables / figures.
    python scripts/evaluate.py                       # default agents, everything
    python scripts/evaluate.py --agents hdrl_ppo ppo_ao --skip-sweeps
Reads results/checkpoints and results/histories; writes results/metrics and results/figures."""
import sys, argparse, pickle, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aoi import config
from aoi.env import BackComEnv
from aoi.baselines import policy_random, policy_exhaustive, rollout
from aoi.ppo import Agent

LABELS = {'hdrl_ppo': 'HDRL-PPO (proposed)', 'hdrl_a2c': 'HDRL-A2C', 'ppo_ao': 'PPO-AO'}
ap = argparse.ArgumentParser()
ap.add_argument('--agents', nargs='+', default=list(LABELS))
ap.add_argument('--skip-latency', action='store_true')
ap.add_argument('--skip-sweeps', action='store_true')
ap.add_argument('--tag', default='', help='suffix for the output files')
args = ap.parse_args()
res = config.results_dir(); p0 = config.make_params(); sfx = f'_{args.tag}' if args.tag else ''


def evaluate(params, policy, E=64, reps=2, seed=100):
    out = []
    for r in range(reps):
        env = BackComEnv(E=E, params=params, seed=seed + r)
        out.append(rollout(env, policy, rng=np.random.default_rng(seed + r)))
    return dict(AoI=float(np.mean([o['AoI'] for o in out])),
                AoI_zone=np.mean([o['AoI_zone'] for o in out], 0).tolist(),
                EH=float(np.mean([o['EH'] for o in out])), outage=float(np.mean([o['outage'] for o in out])))


# ------------------------------------------------------------------ table + Fig. 3
agents, hist, info = {}, {}, {}
for name in args.agents:
    ck = res / 'checkpoints' / f'{name}.pkl'
    if not ck.exists():
        print('missing checkpoint', ck); continue
    agents[name] = pickle.load(open(ck, 'rb'))['agent']
    hist[name] = np.load(res / 'histories' / f'{name}.npy')
    jf = res / 'metrics' / f'train_{name}.json'
    info[name] = json.load(open(jf)) if jf.exists() else {}
label = lambda n: LABELS.get(n, n)

table = {}
for name, ag in agents.items():
    table[label(name)] = evaluate(p0, lambda e, r, ag=ag: ag.policy(False)(e, r))
    table[label(name) + ' [deterministic]'] = evaluate(p0, lambda e, r, ag=ag: ag.policy(True)(e, r))
table['Random'] = evaluate(p0, policy_random)
table['Exhaustive'] = evaluate(p0, policy_exhaustive)
results = dict(table=table, train={n: info[n] for n in info})
print(f"{'method':40s} AoI   r_k   t_k   EH(J)     outage")
for k, v in table.items():
    print(f"{k:40s} {v['AoI']:.2f}  {v['AoI_zone'][0]:.2f}  {v['AoI_zone'][1]:.2f}  {v['EH']:.2e}  {v['outage']:.2f}")

fig, ax = plt.subplots(figsize=(5.4, 3.5))
for i, (name, h) in enumerate(hist.items()):
    sm = np.convolve(h, np.ones(20) / 20, mode='valid')
    ax.plot(h, color=f'C{i}', alpha=.25, lw=.8); ax.plot(np.arange(19, len(h)), sm, color=f'C{i}', lw=1.4, label=label(name))
    bi = info[name].get('best_iter', -1)
    if bi >= 0: ax.plot(bi, h[max(bi - 19, 0):bi + 1].mean(), '*', color=f'C{i}', ms=9, mec='k')
ax.axhline(table['Random']['AoI'], color='purple', ls='--', label='Random')
ax.axhline(table['Exhaustive']['AoI'], color='k', ls=':', label='Exhaustive')
ax.set_xlabel('Training iteration (32 episodes each)'); ax.set_ylabel('Average AoI')
ax.set_title('stars: restored best iteration', fontsize=8); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(res / 'figures' / f'fig3_convergence{sfx}.png', dpi=160); plt.close(fig)

# ------------------------------------------------------------------ Fig. 2 latency
if not args.skip_latency:
    def latency(fn, env, n=60):
        ts = []
        for _ in range(n):
            s = env.observe(); t = time.perf_counter(); fn(env, s); ts.append((time.perf_counter() - t) * 1e3)
            env.step(*fn(env, s))
        return float(np.median(ts))
    lat = {}
    sweeps = [('K', [2, 4, 6, 8, 10]), ('N', [16, 32, 64, 96, 128])]
    for sweep, vals in sweeps:
        for v in vals:
            p = replace(p0, K=v) if sweep == 'K' else replace(p0, N=v)
            env = BackComEnv(E=1, params=p, seed=0); env.reset()
            ag = Agent(env, 'hdrl', nh=256, seed=0); ao = Agent(env, 'ao', nh=256, seed=0); rng = np.random.default_rng(0)
            lat[(sweep, v)] = dict(HDRL=latency(lambda e, s: ag.act(s, True)['exec'], env),
                                   PPO_AO=latency(lambda e, s: ao.act(s, True)['exec'], env),
                                   Random=latency(lambda e, s: policy_random(e, rng), env),
                                   Exhaustive=latency(lambda e, s: policy_exhaustive(e), env, n=15))
    results['latency_ms'] = {f'{a}={b}': v for (a, b), v in lat.items()}
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for ax, (sw, vals) in zip(axs, sweeps):
        for m in ['HDRL', 'PPO_AO', 'Random', 'Exhaustive']:
            ax.semilogy(vals, [lat[(sw, v)][m] for v in vals], marker='o', ms=3, label=m)
        ax.set_xlabel('BSN pairs K' if sw == 'K' else 'STAR-RIS elements N'); ax.grid(alpha=.3, which='both')
    axs[0].set_ylabel('Median decision latency (ms)'); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(res / 'figures' / f'fig2_latency{sfx}.png', dpi=160); plt.close(fig)

# ------------------------------------------------------- Fig. 4 sweeps (model-based)
if not args.skip_sweeps:
    Pcs = [0.10, 0.14, 0.18, 0.22, 0.26]
    f4a = {dt: [evaluate(replace(p0, Pc=P, d_t=dt), policy_exhaustive, E=48, reps=1) for P in Pcs] for dt in [4.0, 8.0, 12.0]}
    f4b = {N: [evaluate(replace(p0, Pc=P, N=N), policy_exhaustive, E=48, reps=1) for P in Pcs] for N in [16, 32, 64]}
    f4c = {K: dict(Exhaustive=evaluate(replace(p0, K=K), policy_exhaustive, E=48, reps=1),
                   Random=evaluate(replace(p0, K=K), policy_random, E=48, reps=1)) for K in [3, 4, 5, 6]}
    results.update(fig4a={str(k): v for k, v in f4a.items()}, fig4b={str(k): v for k, v in f4b.items()},
                   fig4c={str(k): v for k, v in f4c.items()})
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    ax = axs[0]; ax2 = ax.twinx()
    for dt, c in zip(f4a, ['C0', 'C1', 'C2']):
        ax.plot(Pcs, [r['AoI_zone'][1] for r in f4a[dt]], c + '-o', ms=3, label=f'AoI t_k, d_t={dt:g} m')
        ax2.plot(Pcs, [r['EH'] for r in f4a[dt]], c + ':^', ms=3)
    ax.set_xlabel('CE transmit power Pc (W)'); ax.set_ylabel('AoI of t_k'); ax2.set_ylabel('Average EH per slot (J), dotted'); ax.legend(fontsize=6)
    ax = axs[1]; ax2 = ax.twinx(); w = 0.008
    for i, N in enumerate(f4b):
        ax.bar(np.array(Pcs) + (i - 1) * w, [r['AoI'] for r in f4b[N]], w, label=f'N={N}')
    ax2.plot(Pcs, [r['EH'] for r in f4b[16]], 'k-o', ms=3)
    ax.set_xlabel('Pc (W)'); ax.set_ylabel('Average AoI'); ax2.set_ylabel('Average EH (J)'); ax.legend(fontsize=6)
    ax = axs[2]; Ks = list(f4c); x = np.arange(len(Ks))
    ax.bar(x - .2, [f4c[k]['Exhaustive']['AoI_zone'][0] for k in Ks], .2, label='Exhaustive r_k')
    ax.bar(x, [f4c[k]['Exhaustive']['AoI_zone'][1] for k in Ks], .2, label='Exhaustive t_k')
    ax.plot(x, [f4c[k]['Random']['AoI'] for k in Ks], 'k-o', ms=3, label='Random (overall)')
    ax.set_xticks(x); ax.set_xticklabels(Ks); ax.set_xlabel('BSN pairs K'); ax.set_ylabel('AoI'); ax.legend(fontsize=6)
    for a in axs: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(res / 'figures' / f'fig4_sweeps{sfx}.png', dpi=160); plt.close(fig)

json.dump(results, open(res / 'metrics' / f'results{sfx}.json', 'w'), indent=1)
print('saved metrics and figures in', res)
