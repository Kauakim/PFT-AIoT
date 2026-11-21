#!/usr/bin/env python3
"""Train one learner.  Example:
    python scripts/train.py --name hdrl_ppo --mode hdrl --algo ppo --iters 2000
Defaults come from `.env` (see .env.example); command-line flags override them."""
import sys, argparse, pickle, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aoi import config
from aoi.env import BackComEnv
from aoi.ppo import Agent, StopConfig

g = config.get
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True, help='run name (files are saved under results/ with this name)')
ap.add_argument('--mode', choices=['hdrl', 'ao'], default='hdrl')
ap.add_argument('--algo', choices=['ppo', 'a2c'], default='ppo')
ap.add_argument('--iters', type=int, default=g('ITERS', 1500))
ap.add_argument('--seed', type=int, default=g('SEED', 3))
ap.add_argument('--n-envs', type=int, default=g('N_ENVS', 32))
ap.add_argument('--hidden', type=int, default=g('HIDDEN', 256))
ap.add_argument('--lr', type=float, default=g('LR', 3e-4))
ap.add_argument('--lr-llc', type=float, default=g('LR_LLC', 6e-4))
ap.add_argument('--lr-final-frac', type=float, default=g('LR_FINAL_FRAC', 1.0))
ap.add_argument('--ent', type=float, default=g('ENTROPY_COEF', 1e-3))
ap.add_argument('--sep-adv', type=int, default=int(g('SEPARATE_ADV', False, bool)))
ap.add_argument('--gamma-llc', type=float, default=g('GAMMA_LLC', 0.6))
ap.add_argument('--no-stop', action='store_true', help='disable early stopping (best weights are still restored)')
args = ap.parse_args()

p = config.make_params()
res = config.results_dir()
env = BackComEnv(E=args.n_envs, params=p, seed=g('ENV_SEED', 11))
agent = Agent(env, args.mode, args.algo, nh=args.hidden, seed=args.seed, lr=args.lr, lr_L=args.lr_llc,
              ent=args.ent, sep_adv=bool(args.sep_adv), gamma_L=args.gamma_llc)
stop = StopConfig(window=g('STOP_WINDOW', 20), warmup=g('STOP_WARMUP', 40), div_tol=g('STOP_DIVERGENCE_TOL', 0.15),
                  div_patience=g('STOP_DIVERGENCE_PATIENCE', 40), plateau_patience=g('STOP_PLATEAU_PATIENCE', 400),
                  min_delta=g('STOP_MIN_DELTA', 0.01), enabled=not args.no_stop)

logf = open(res / 'logs' / f'{args.name}.log', 'w')
def log(msg):
    print(msg, flush=True); logf.write(msg + '\n'); logf.flush()

log(f'run {args.name}: mode={args.mode} algo={args.algo} args={vars(args)}')
t0 = time.time()
out = agent.train(args.iters, log=25, stop=stop, lr_final_frac=args.lr_final_frac, log_fn=log)
log(f"stopped at iteration {out['last_iter']} ({out['reason']}); best smoothed AoI {out['best_smooth']:.3f} "
    f"at iteration {out['best_iter']} (weights restored); {time.time() - t0:.0f} s")

agent.env = None
with open(res / 'checkpoints' / f'{args.name}.pkl', 'wb') as f:
    pickle.dump(dict(agent=agent, params=p), f)
np.save(res / 'histories' / f'{args.name}.npy', out['hist'])
json.dump(dict(name=args.name, args=vars(args), best_iter=out['best_iter'], best_smooth=out['best_smooth'],
               last_iter=out['last_iter'], reason=out['reason']),
          open(res / 'metrics' / f'train_{args.name}.json', 'w'), indent=1)
