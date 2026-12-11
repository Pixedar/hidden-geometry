"""Controls for the up/down lead of the dense views.

The dense views suggested that the generator increasingly favours the vertical motion of the
right-hand (blue) ball. Is that about vertical motion (image up/down), about the blue ball, or
about the right-hand position? And does it survive a second noise seed?

Conditions, 24 x 24 two-ball clips each:
  base   red left, blue right          (torus24, generator noise seed 0)
  seed1  the same clips, generator noise seed 1
  swap   red right, blue left           (torus_swap)
  rot    red on top, blue below         (torus_rot: the scene turned 90 degrees)

Measure: the share of the (z-scored) representation explained by each motion component,
  share(c) = mean over units of corr(unit, c)^2,
with c = cos (horizontal) and sin (vertical) of each ball's direction, in image coordinates.
A shuffled-clip null gives the floor (about 1/576).
"""
import argparse, json, os
import numpy as np
from hg.analyze import zs
from hg.stimuli import WORLDS

STREAMS = {'vjepa_enc': ('vjepa2', 'enc'), 'cos_llm_video': ('cosmos_reason', 'llm_video'),
           'cos_gen_obs': ('cosmos_gen', 'obs'), 'cos_gen_imag': ('cosmos_gen', 'imag')}
CONDS = {'base': ('acts', 'torus24'), 'seed1': ('acts_seed1', 'torus24'),
         'swap': ('acts', 'torus_swap'), 'rot': ('acts', 'torus_rot')}


def shares(X, comps):
    Z = zs(X.astype(np.float32))
    Z = Z / (np.linalg.norm(Z, axis=0, keepdims=True) + 1e-9)
    out = {}
    for k, c in comps.items():
        c = (c - c.mean()) / (np.linalg.norm(c - c.mean()) + 1e-12)
        out[k] = float(((c @ Z) ** 2).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', default='results/updown.json')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for cond, (d, wname) in CONDS.items():
        m = WORLDS[wname]().meta()
        comps = {'red_h': np.cos(m['theta1']), 'red_v': np.sin(m['theta1']),
                 'blue_h': np.cos(m['theta2']), 'blue_v': np.sin(m['theta2'])}
        perm = rng.permutation(len(m['theta1']))
        res[cond] = {}
        for s, (model, key) in STREAMS.items():
            path = f'{a.root}/{d}/{model}__{wname}.npz'
            if not os.path.exists(path):
                continue
            A = np.load(path)[key]
            L = A.shape[1]
            rows, null = [], []
            for l in range(L):
                rows.append(shares(A[:, l], comps))
                null.append(max(shares(A[perm, l], comps).values()))
            res[cond][s] = {'layers': list(range(L)),
                            'shares': {k: [r[k] for r in rows] for k in comps}, 'null': null}
            last = rows[-1]
            q = rows[3 * L // 4]
            print(f'{cond:5s} {s:14s} L{3*L//4}: ' + ' '.join(f'{k}={100*v:.1f}' for k, v in q.items())
                  + f' | L{L-1}: ' + ' '.join(f'{k}={100*v:.1f}' for k, v in last.items())
                  + f' | null {100*null[-1]:.2f}', flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
