"""Configuration loader: reads `.env` (if present) and the process environment.
No third-party dependency.  Process environment variables win over `.env`."""
import os
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path):
    vals = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            vals[k.strip()] = v.split('#')[0].strip().strip('"').strip("'")
    return vals


_DOTENV = _load_dotenv(ROOT / '.env')


def get(name, default, cast=None):
    raw = os.environ.get(name, _DOTENV.get(name))
    if raw is None or raw == '':
        return default
    cast = cast or type(default)
    if cast is bool:
        return str(raw).lower() in ('1', 'true', 'yes', 'on')
    return cast(raw)


def results_dir():
    d = ROOT / get('RESULTS_DIR', 'results')
    for sub in ('checkpoints', 'histories', 'logs', 'metrics', 'figures'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def make_params():
    """System parameters; any field of `Params` can be overridden with PARAM_<NAME>
    (e.g. PARAM_PC=0.26, PARAM_N=32)."""
    from .env import Params
    p = Params()
    upd = {}
    for f in fields(Params):
        key = 'PARAM_' + f.name.upper()
        if os.environ.get(key, _DOTENV.get(key)) not in (None, ''):
            upd[f.name] = get(key, getattr(p, f.name))
    return replace(p, **upd)
