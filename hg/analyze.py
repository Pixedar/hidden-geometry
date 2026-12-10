"""Characterise the geometry of recorded activity.

    python -m hg.analyze --acts acts --out results

Writes results/metrics.json (every number below, per stream and layer),
results/viewer.json (3-D coordinates for the interactive viewer) and figures
in results/figures/.

Probes are linear and always tested on conditions they never saw: a direction
code is trained on two backgrounds and tested on the third, a code for the red
ball is tested on directions of the blue ball it never saw, a physics code is
tested on launches it never saw (with both playback directions held out together).
"""
import argparse
import json
import os

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV, RidgeClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hg import stimuli

STREAMS = [
    # key,                 file,            array,       label
    ('vjepa_enc',      'vjepa2',        'enc',       'V-JEPA 2 encoder'),
    ('cos_vis',        'cosmos_reason', 'vis',       'Cosmos 3 vision tower'),
    ('cos_llm_video',  'cosmos_reason', 'llm_video', 'Cosmos 3 reasoner, video tokens'),
    ('cos_llm_last',   'cosmos_reason', 'llm_last',  'Cosmos 3 reasoner, answer position'),
    ('cos_gen_obs',    'cosmos_gen',    'obs',       'Cosmos 3 generator, given frames'),
    ('cos_gen_imag',   'cosmos_gen',    'imag',      'Cosmos 3 generator, imagined frames'),
]
ALPHAS = np.logspace(-1, 6, 15)


# ----------------------------------------------------------------- utilities
def zs(X):
    """Standardise every unit across clips, so a few very large units cannot dominate the
    geometry (transformers carry such outlier units). Near-constant units are not inflated."""
    X = X - X.mean(0)
    s = X.std(0)
    return X / np.maximum(s, 1e-2 * np.median(s) + 1e-12)


def ridge_cv(X, Y, groups, n_splits):
    """Held-out-group predictions of a standardised ridge regression."""
    Y = Y.reshape(len(Y), -1).astype(np.float64)
    pred = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits).split(X, Y, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
        m.fit(X[tr], Y[tr])
        pred[te] = m.predict(X[te]).reshape(len(te), -1)
    r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return float(r2.mean()), pred


def clf_cv(X, y, groups, n_splits):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=ALPHAS))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return float((pred == y).mean())


def angle_err(pred_cs, theta):
    a = np.arctan2(pred_cs[:, 1], pred_cs[:, 0])
    d = np.angle(np.exp(1j * (a - theta)))
    return float(np.degrees(np.abs(d)).mean())


def twonn(X):
    """Intrinsic dimension, maximum-likelihood TwoNN (Facco et al. 2017)."""
    X = X - X.mean(0)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    np.fill_diagonal(D, np.inf)
    r = np.sort(D, 1)[:, :2]
    ok = r[:, 0] > 1e-9 * np.nanmax(r[:, 1])
    mu = r[ok, 1] / r[ok, 0]
    return float(ok.sum() / np.log(mu).sum())


def harmonic_power(C, kmax=6):
    """Share of the variance of a closed curve C (n_angles x D) in each Fourier harmonic."""
    n = len(C)
    F = np.fft.fft(C - C.mean(0), axis=0)               # (n, D)
    P = (np.abs(F) ** 2).sum(1)[1:n // 2 + 1]           # harmonics 1..n/2
    P = P / P.sum()
    return P[:kmax].tolist()


def ph(X, maxdim, n_perm=None):
    """Persistent homology; bar lifetimes are divided by the point cloud's diameter.
    n_perm: greedy furthest-point landmarks, which keep the shape and make H2 affordable."""
    from ripser import ripser
    X = X - X.mean(0)
    diam = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)).max()
    dg = ripser(X, maxdim=maxdim, n_perm=n_perm)['dgms']
    out = {}
    for d in range(1, maxdim + 1):
        life = np.sort((dg[d][:, 1] - dg[d][:, 0]) / diam)[::-1] if len(dg[d]) else np.zeros(1)
        out[f'H{d}'] = life[:4].tolist()
    return out, [g.tolist() for g in dg]


def pca(X, k):
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T, (S[:k] ** 2 / (S ** 2).sum()).tolist()


def gram(X):
    """Centred linear Gram matrix scaled to unit Frobenius norm: linear CKA is then a dot product."""
    X = zs(X)
    K = X @ X.T
    return K / np.linalg.norm(K)


def direction_grams(A, theta_idx):
    """Per layer: Gram matrix of the 24 direction means. Averaging over backgrounds, colours and sizes
    first keeps background identity, which dominates raw activity, out of the comparison."""
    out = []
    for l in range(A.shape[1]):
        X = zs(A[:, l].astype(np.float64))
        out.append(gram(np.stack([X[theta_idx == k].mean(0) for k in range(24)])))
    return out


def cka_grid(GA, GB):
    return [[float((ga * gb).sum()) for gb in GB] for ga in GA]


def knn(X, k=10):
    X = zs(X)
    sq = (X ** 2).sum(1)
    D = sq[:, None] + sq[None] - 2 * X @ X.T
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, 1)[:, :k]


def mutual_knn(NA, NB):
    """Share of nearest neighbours two representations agree on (Huh et al. 2024): 1 = same
    neighbourhood structure, chance = k / n."""
    k = NA.shape[1]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(NA, NB)]))


CONVERGE = [('cos_llm_video', 'cos_gen_obs'), ('vjepa_enc', 'cos_llm_video'),
            ('vjepa_enc', 'cos_gen_obs'), ('cos_vis', 'cos_llm_video')]


def convergence(acts):
    """Mutual-kNN agreement between streams for every pair of layers, averaged over the three worlds."""
    out = {}
    for w in ('direction', 'torus', 'gravity'):
        data = load(acts, w)
        nn = {k: [knn(A[:, l].astype(np.float64)) for l in range(A.shape[1])]
              for k, A in data.items() if not k.startswith('_')}
        for x, y in CONVERGE:
            if x in nn and y in nn:
                M = np.array([[mutual_knn(a, b) for b in nn[y]] for a in nn[x]])
                out.setdefault(f'{x}|{y}', []).append(M)
    return {p: np.mean(v, 0).round(4).tolist() for p, v in out.items()}


# ------------------------------------------------------------- baselines
def baselines(world):
    """Raw-pixel and perfect-tracking features for each clip."""
    pix, traj = [], []
    for i, it in enumerate(world.items):
        v = world.video(i).astype(np.float32).mean(-1) / 255.0           # (T, S, S)
        pix.append(v.reshape(stimuli.T, 16, 16, 16, 16).mean((2, 4)).ravel())
        if world.name == 'direction':
            p = stimuli._straight_path(np.array([it['cx'], it['cy']]), it['theta'], 150.0)
        elif world.name == 'torus':
            p = np.concatenate([stimuli._straight_path(np.array([80.0, 128.0]), it['theta1'], 90.0),
                                stimuli._straight_path(np.array([176.0, 128.0]), it['theta2'], 90.0)], 1)
        else:
            p = world.trajectory(it)[0]
            p = p[::-1] if it['reversed'] else p
        traj.append(np.asarray(p, np.float32).ravel())
    return {'pixels': np.stack(pix)[:, None], 'trajectory': np.stack(traj)[:, None]}


# ------------------------------------------------------------- per world
def direction_layer(X, meta):
    X = zs(X)
    th, bg, col = meta['theta'], meta['bg'], meta['color']
    r_dir, p_dir = ridge_cv(X, np.c_[np.cos(th), np.sin(th)], bg, 3)
    r_ax, _ = ridge_cv(X, np.c_[np.cos(2 * th), np.sin(2 * th)], bg, 3)
    C = np.stack([X[meta['theta_idx'] == k].mean(0) for k in range(24)])
    loop, _ = ph(C, 1)
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
    opp = np.mean([D[k, (k + 12) % 24] for k in range(24)]) / D[np.triu_indices(24, 1)].mean()
    return dict(dir_r2=r_dir, axis_r2=r_ax, dir_err=angle_err(p_dir, th),
                color_acc=clf_cv(X, col, meta['theta_idx'], 4), bg_acc=clf_cv(X, bg, meta['theta_idx'], 4),
                harmonics=harmonic_power(C), loop=loop['H1'][0], opposite=float(opp), id=twonn(X))


def torus_layer(X, meta):
    X = zs(X)
    t1, t2 = meta['theta1'], meta['theta2']
    r1, p1 = ridge_cv(X, np.c_[np.cos(t1), np.sin(t1)], meta['i2'], 4)
    r2, p2 = ridge_cv(X, np.c_[np.cos(t2), np.sin(t2)], meta['i1'], 4)
    # Two-way decomposition of the 16 x 16 grid: activity = mean + f(theta1) + g(theta2) + interaction.
    # A torus is an additive code whose two parts are loops in independent subspaces.
    G = X.reshape(16, 16, -1)                                 # (theta1, theta2, D)
    mu = G.mean((0, 1))
    f, g = G.mean(1) - mu, G.mean(0) - mu
    total = ((G - mu) ** 2).sum()
    sep = float(16 * ((f ** 2).sum() + (g ** 2).sum()) / total)
    Uf = np.linalg.svd(f, full_matrices=False)[2][:2]
    Ug = np.linalg.svd(g, full_matrices=False)[2][:2]
    overlap = float(((Uf @ Ug.T) ** 2).sum() / 2)            # 0 = orthogonal loop planes, 1 = same plane
    # Persistent homology of all 256 clips (or of the additive part alone) did not resolve a torus at
    # 16 samples per loop: the loops are crumpled (see harm1/harm2). Finer worlds are planned for E02.
    Xc = (G - mu).reshape(256, -1)                            # every clip, measured in the two loop planes
    phi = np.c_[np.arctan2(Xc @ Uf[1], Xc @ Uf[0]), np.arctan2(Xc @ Ug[1], Xc @ Ug[0])]
    return dict(t1_r2=r1, t2_r2=r2, t1_err=angle_err(p1, t1), t2_err=angle_err(p2, t2),
                separable=sep, loop1=ph(f, 1)[0]['H1'][0], loop2=ph(g, 1)[0]['H1'][0],
                harm1=harmonic_power(f, 3), harm2=harmonic_power(g, 3), overlap=overlap,
                id=twonn(X), phi=np.round(phi, 3).tolist())


def gravity_layer(X, meta):
    pair = np.arange(len(X)) // 2
    rg, _ = ridge_cv(X, (meta['g'] - meta['g'].mean()) / meta['g'].std(), pair, 5)
    re, _ = ridge_cv(X, (meta['e'] - meta['e'].mean()) / meta['e'].std(), pair, 5)
    return dict(g_r2=rg, e_r2=re, arrow_acc=clf_cv(X, meta['reversed'], pair, 5))


LAYER_FN = {'direction': direction_layer, 'torus': torus_layer, 'gravity': gravity_layer}


# ------------------------------------------------------------- verbal readout
def verbal(lens, meta, world):
    """What the reasoner would say, read through its own unembedding at every layer."""
    p = np.exp(lens - lens.max(-1, keepdims=True))
    p = p / p.sum(-1, keepdims=True)
    out = {}
    if world in ('direction', 'torus'):
        vec = np.stack([p[..., 3] - p[..., 2], p[..., 0] - p[..., 1]], -1)       # right-left, up-down
        th = meta['theta'] if world == 'direction' else meta['theta1']
        out['say_err'] = [angle_err(vec[:, l], th) for l in range(vec.shape[1])]
        if world == 'torus':
            out['say_err_other'] = [angle_err(vec[:, l], meta['theta2']) for l in range(vec.shape[1])]
    else:
        fwd = 1 - meta['reversed']
        out['say_acc'] = [float(((p[:, l, 0] > p[:, l, 1]) == fwd).mean()) for l in range(p.shape[1])]
        out['say_p_forward'] = [float(p[:, l, 0].mean()) for l in range(p.shape[1])]
    return out


# ------------------------------------------------------------- main
def load(acts, world):
    out = {}
    for key, f, arr, _ in STREAMS:
        path = f'{acts}/{f}__{world}.npz'
        if os.path.exists(path):
            d = np.load(path)
            out[key] = d[arr].astype(np.float32)
            if f == 'cosmos_reason':
                out['_lens'] = d['lens']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acts', default='acts')
    ap.add_argument('--out', default='results')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--threads', type=int, default=2, help='BLAS threads per process; '
                    'jobs x threads should not exceed the real CPU quota (cloud containers often report more)')
    ap.add_argument('--worlds', default='direction,torus,gravity',
                    help='worlds to (re)compute; metrics of the others are kept from an earlier run')
    a = ap.parse_args()
    from joblib import parallel_config
    from threadpoolctl import threadpool_limits
    threadpool_limits(a.threads * 2)
    with parallel_config(backend='loky', inner_max_num_threads=a.threads):
        run(a)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    metrics = {'streams': {k: lab for k, _, _, lab in STREAMS}}
    viewer = {}
    for name, store in (('metrics.json', metrics), ('viewer.json', viewer)):
        if os.path.exists(f'{a.out}/{name}'):
            old = json.load(open(f'{a.out}/{name}'))
            store.update({k: v for k, v in old.items() if k != 'streams'})
    for wname in [w for w in a.worlds.split(',') if w]:
        world = stimuli.WORLDS[wname]()
        meta = world.meta()
        data = load(a.acts, wname)
        data.update(baselines(world))
        lens = data.pop('_lens', None)
        res = {}
        for key, A in data.items():
            print(wname, key, A.shape, flush=True)
            res[key] = Parallel(n_jobs=a.jobs)(
                delayed(LAYER_FN[wname])(A[:, l].astype(np.float64), meta) for l in range(A.shape[1]))
        if lens is not None:
            res['verbal'] = verbal(lens, meta, wname)
        if wname == 'torus':
            viewer['torus_angles'] = {k: [d.pop('phi') for d in res[k]] for k in res if k != 'verbal'}
        if wname in ('direction', 'torus'):
            viewer[wname] = viewer_coords(data, meta, wname)
        metrics[wname] = res
        with open(f'{a.out}/metrics.json', 'w') as fh:
            json.dump(metrics, fh)
        with open(f'{a.out}/viewer.json', 'w') as fh:
            json.dump(viewer, fh, separators=(',', ':'))
    for wname in ('direction', 'torus'):            # viewer data missing from an interrupted run
        if wname not in viewer:
            viewer[wname] = viewer_coords(load(a.acts, wname), stimuli.WORLDS[wname]().meta(), wname)
    # Cross-model similarity of the direction geometry (cheap, always recomputed)
    data = load(a.acts, 'direction')
    data.pop('_lens', None)
    tidx = stimuli.Direction().meta()['theta_idx']
    grams = {k: direction_grams(A, tidx) for k, A in data.items()}
    keys = list(grams)
    metrics['direction']['cka'] = {f'{x}|{y}': cka_grid(grams[x], grams[y])
                                   for n, x in enumerate(keys) for y in keys[n + 1:]}
    metrics['convergence'] = convergence(a.acts)
    with open(f'{a.out}/metrics.json', 'w') as fh:
        json.dump(metrics, fh)
    with open(f'{a.out}/viewer.json', 'w') as fh:
        json.dump(viewer, fh, separators=(',', ':'))
    print('done')


def viewer_coords(data, meta, wname):
    """First three principal components per layer (direction world: of the 24 direction means)."""
    out = {}
    for key, A in data.items():
        if key.startswith(('pix', 'traj', '_')):
            continue
        layers = []
        for l in range(A.shape[1]):
            X = zs(A[:, l].astype(np.float64))
            if wname == 'direction':
                X = np.stack([X[meta['theta_idx'] == k].mean(0) for k in range(24)])
            P = pca(X, 3)[0]
            layers.append(np.round(P / max(np.abs(P).max(), 1e-12), 4).tolist())
        out[key] = layers
    return out


if __name__ == '__main__':
    main()
