"""3-D coordinates of the densely sampled worlds, layer by layer, for docs/dense_viewer.html.

For every stream and kept layer: z-score units, reduce to 50 PCs, then
  * pca  - the top 4 principal components (the viewer picks 3 of them),
  * iso  - a 3-D Isomap embedding (geodesic distances on a 10-NN graph),
  * ev   - variance explained by PC1..PC4,
  * grid - share of each clip's 8 nearest neighbours (in the 50-PC space) that are its
           neighbours on the stimulus grid. 1.0 = a clean surface with the stimulus layout;
           chance is about 8/N.
Each layer is rotated (orthogonal Procrustes) onto the previous one so that the animation
from layer to layer shows real change, not arbitrary flips of the axes.
"""
import argparse, base64, json, os
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors
from scipy.linalg import orthogonal_procrustes

from hg.analyze import zs
from hg.stimuli import WORLDS

STREAMS = {   # name -> (model file, array key)
    'vjepa_enc': ('vjepa2', 'enc'),
    'cos_vis': ('cosmos_reason', 'vis'),
    'cos_llm_video': ('cosmos_reason', 'llm_video'),
    'cos_gen_obs': ('cosmos_gen', 'obs'),
    'cos_gen_imag': ('cosmos_gen', 'imag'),
}


def grid_neighbours(world):
    """Boolean (N, N): pairs within one step on the circular stimulus grid."""
    m = world.meta()
    if 'i1' in m:
        g = np.stack([m['i1'], m['i2']], 1)
        n = int(g.max()) + 1
        d = np.abs(g[:, None, :] - g[None, :, :])
        d = np.minimum(d, n - d)
        return d.max(-1) <= 1
    t = m['theta_idx']
    d = np.abs(t[:, None] - t[None, :])
    d = np.minimum(d, 360 - d)
    return d <= 4


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype('<i2').tobytes()).decode()


def embed(X, prev_p, prev_i, gridnb, k_iso):
    Z = PCA(50, svd_solver='randomized', random_state=0).fit(zs(X.astype(np.float32)))
    S = Z.transform(zs(X.astype(np.float32)))
    ev = (Z.explained_variance_ratio_[:4]).tolist()
    p = S[:, :4] / (S[:, :4].std() + 1e-9)
    try:
        iso = Isomap(n_neighbors=k_iso, n_components=3).fit_transform(S)
        iso = (iso - iso.mean(0)) / (iso.std() + 1e-9)
    except Exception:
        iso = p[:, :3].copy()
    if prev_p is not None:
        R, _ = orthogonal_procrustes(p, prev_p); p = p @ R
        R, _ = orthogonal_procrustes(iso, prev_i); iso = iso @ R
    nn = NearestNeighbors(n_neighbors=9).fit(S).kneighbors(S, return_distance=False)[:, 1:]
    grid = float(gridnb[np.arange(len(S))[:, None], nn].mean())
    return p, iso, ev, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acts', default='acts')
    ap.add_argument('--out', default='results/dense_view.json')
    ap.add_argument('--worlds', default='torus_dense,direction_dense')
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    res = {}
    with threadpool_limits(a.threads):
        for wname in a.worlds.split(','):
            world = WORLDS[wname]()
            m = world.meta()
            gridnb = grid_neighbours(world)
            params = ({'theta1': m['i1'].tolist(), 'theta2': m['i2'].tolist(), 'steps': int(m['i1'].max()) + 1}
                      if 'i1' in m else {'theta': m['theta_idx'].tolist(), 'steps': 360})
            out = {'n': len(world), 'params': params, 'streams': {}}
            files = {}
            for sname, (model, key) in STREAMS.items():
                path = f'{a.acts}/{model}__{wname}.npz'
                if not os.path.exists(path):
                    print('missing', path); continue
                if path not in files:
                    files[path] = np.load(path)
                A = files[path][key]
                L = A.shape[1]
                layers = sorted(set(list(range(1, L, 2)) + [L - 1]))
                P, I, EV, G = [], [], [], []
                prev_p = prev_i = None
                for l in layers:
                    p, iso, ev, grid = embed(A[:, l], prev_p, prev_i, gridnb, 10 if 'i1' in m else 8)
                    prev_p, prev_i = p, iso
                    P.append(p); I.append(iso); EV.append(ev); G.append(grid)
                    print(wname, sname, l, 'ev', np.round(ev, 3), 'grid', round(grid, 3), flush=True)
                P, I = np.stack(P), np.stack(I)
                sp, si = 32000 / np.abs(P).max(), 32000 / np.abs(I).max()
                out['streams'][sname] = {'layers': layers, 'pca': b64(np.round(P * sp)), 'pca_scale': float(1 / sp),
                                         'iso': b64(np.round(I * si)), 'iso_scale': float(1 / si),
                                         'ev': [[float(v) for v in e] for e in EV], 'grid': [float(g) for g in G]}
            res[wname] = out
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'))
    print('wrote', a.out, os.path.getsize(a.out) / 1e6, 'MB')


if __name__ == '__main__':
    main()
