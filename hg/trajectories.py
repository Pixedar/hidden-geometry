"""E02 analysis: the geometry of trajectories and transformations.

    python -m hg.trajectories --pack pack --clips data/e02_clips.json --out results/e02

Reads the arrays packed by `hg.extract_e02 --model pack`: for every stream a trajectory per clip,
one point per time step. Everything is measured before labels are used; family labels enter only
where a test holds families out or asks what a structure is. Writes results/e02/metrics.json.

Streams, each on its own time grid (orig view: 33 frames over 4 s):
  pixels  32 x 32 RGB frames (appearance baseline), pooled to every model's grid
  vis     Cosmos vision tower, per frame (encodes each frame alone: a per-frame appearance model)
  vjepa   V-JEPA 2 encoder, 16 tubelets of 2 frames (0.25 s)
  llm     Cosmos reasoner at the video tokens of each frame (causal: frame t sees frames <= t)
  gen     Cosmos generator, 9 latent frames (the first is frame 0, then 4 frames = 0.5 s each)

Controls built in: shuffled frame order, a static clip (middle frame repeated: position alone),
reversed playback, a second time scale (dense: 16 fps over 2 s), held-out scene families,
cross-clip (shuffled-pair) nulls, two noise seeds for imagination, bootstrap intervals over clips.
"""
import argparse
import json
import os

import numpy as np

STREAMS = ['pixels', 'vis', 'vjepa', 'llm', 'gen']
NAME = {'pixels': 'raw pixels', 'vis': 'Cosmos vision tower', 'vjepa': 'V-JEPA 2 encoder',
        'llm': 'Cosmos reasoner', 'gen': 'Cosmos generator'}
GRID = {'pixels': 'frame', 'vis': 'frame', 'llm': 'frame', 'vjepa': 'tubelet', 'gen': 'latent'}
DT = {'frame': 0.125, 'tubelet': 0.25, 'latent': 0.5}          # seconds per step in the orig view
DEPTHS = {'vis': [0, 9, 18, 27], 'vjepa': [0, 3, 6, 9, 12, 15, 18, 21, 24],
          'llm': [0, 4, 8, 12, 16, 20, 24, 28], 'gen': [0, 4, 8, 12, 16, 20, 24, 28], 'pixels': [0]}
LAYERS = {'vis': 27, 'vjepa': 24, 'llm': 28, 'gen': 28, 'pixels': 1}
RNG = np.random.default_rng(0)
NB = 1000


def perm(idx):
    return np.random.default_rng(1000 + idx).permutation(33)


def boot(x, stat=np.nanmean, n=NB):
    """Statistic with a 95 % bootstrap interval over clips (rows of x)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x) if x.ndim == 1 else np.isfinite(x).all(tuple(range(1, x.ndim)))
    x = x[ok]
    if len(x) < 3:
        return [float('nan')] * 3
    b = [stat(x[RNG.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(stat(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def to_grid(P, grid):
    """Frame-level array (N, 33, D) pooled to a model's time grid."""
    if grid == 'frame':
        return P
    if grid == 'tubelet':
        return 0.5 * (P[:, 0:32:2] + P[:, 1:32:2])
    return np.concatenate([P[:, :1]] + [P[:, 4 * j - 3:4 * j + 1].mean(1, keepdims=True) for j in range(1, 9)], 1)


# ----------------------------------------------------------------- data
class Data:
    def __init__(self, pack, clips):
        self.pack = pack
        self.clips = json.load(open(clips))
        self.N = len(self.clips)
        self.family = np.array([c['family'] for c in self.clips])
        self.fams = sorted(set(self.family))
        self.arr = {}
        for f in os.listdir(pack):
            if f.endswith('.npy') and '__' in f:
                key, cond = f[:-4].split('__')
                self.arr[(key, cond)] = np.load(f'{pack}/{f}', mmap_mode='r')
        small = np.load(f'{pack}/small.npz')
        for view in ('fast', 'dense'):
            P = np.stack([small[f'{c["idx"]:03d}_{view}'] for c in self.clips]).astype(np.float32)
            self.arr[('pixels', 'orig' if view == 'fast' else 'dense')] = P.reshape(self.N, 1, 33, -1)
        P = self.arr[('pixels', 'orig')]
        self.arr[('pixels', 'rev')] = P[:, :, ::-1]
        self.arr[('pixels', 'shuf')] = np.stack([P[n][:, perm(c['idx'])] for n, c in enumerate(self.clips)])
        self.arr[('pixels', 'static')] = np.repeat(P[:, :, 16:17], 33, 2)
        self.arr[('pixels', 'rev32')] = np.concatenate([P[:, :, :32][:, :, ::-1], P[:, :, 32:]], 2)
        self.norm = {}

    def has(self, s, cond):
        return (s, cond) in self.arr

    def depths(self, s):
        return range(self.arr[(s, 'orig')].shape[1])

    def raw(self, s, cond, d):
        X = np.asarray(self.arr[(s, cond)][:, d], np.float64)              # (N, T, D)
        return X

    def X(self, s, cond, d, grid=None, centre=True):
        """Trajectories standardised with the unit statistics of the orig condition (all clips and steps).
        `grid` pools pixels to another stream's time grid. `centre` removes, at every time step, the mean
        over clips of the same condition: what is locked to the position in the clip rather than to its
        content (a frozen clip moves through V-JEPA 2's pooled space faster than a real one)."""
        key = (s, d, grid)
        if key not in self.norm:
            Z = self.raw(s, 'orig', d)
            if grid:
                Z = to_grid(Z, grid)
            Z = Z[np.isfinite(Z[:, 0, 0])].reshape(-1, Z.shape[-1])
            mu, sd = Z.mean(0), Z.std(0)
            self.norm[key] = (mu, np.maximum(sd, 1e-2 * np.median(sd) + 1e-12))
        X = self.raw(s, cond, d)
        if grid:
            X = to_grid(X, grid)
        mu, sd = self.norm[key]
        X = (X - mu) / sd
        if centre:
            X = X - np.nanmean(X, 0, keepdims=True)
        return X


# ----------------------------------------------------------------- shape descriptors
def describe(X, scale):
    """Label-free shape of every trajectory X (N, T, D). `scale`: typical distance between different
    clips' mean states, so that speeds are comparable across streams and depths."""
    N, T, _ = X.shape
    d = np.diff(X, axis=1)
    v = np.linalg.norm(d, axis=-1)                                         # step lengths (N, T-1)
    u = d / np.maximum(v, 1e-9)[..., None]
    cos = np.clip((u[:, 1:] * u[:, :-1]).sum(-1), -1, 1)
    curv = np.degrees(np.arccos(cos)).mean(1)                             # mean turning angle
    net = np.linalg.norm(X[:, -1] - X[:, 0], axis=-1)
    taus = np.arange(1, T // 2 + 1)
    msd = np.stack([((X[:, t:] - X[:, :-t]) ** 2).sum(-1).mean(1) for t in taus], 1)
    lt = np.log(taus)
    lm = np.log(np.maximum(msd, 1e-12))
    alpha = ((lt - lt.mean()) * (lm - lm.mean(1, keepdims=True))).sum(1) / ((lt - lt.mean()) ** 2).sum()
    Xc = X - X.mean(1, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(Xc @ Xc.transpose(0, 2, 1)), 0, None)
    pr = ev.sum(1) ** 2 / np.maximum((ev ** 2).sum(1), 1e-24)            # participation ratio of the path
    sq = (X ** 2).sum(-1)
    D = np.sqrt(np.maximum(sq[:, :, None] + sq[:, None] - 2 * X @ X.transpose(0, 2, 1), 0))
    iu = np.triu_indices(T, 1)
    lag = (iu[1] - iu[0]).astype(float)
    dr = D[:, iu[0], iu[1]]
    # departure: rank correlation of distance with time lag (1 = keeps leaving, low = returns)
    rl = np.argsort(np.argsort(lag)).astype(float)
    rd = np.argsort(np.argsort(dr, 1), 1).astype(float)
    dep = ((rd - rd.mean(1, keepdims=True)) * (rl - rl.mean())).sum(1) / (
        np.sqrt(((rd - rd.mean(1, keepdims=True)) ** 2).sum(1) * ((rl - rl.mean()) ** 2).sum()) + 1e-12)
    h = T // 2                                                             # dimension early vs late in the path
    pr_half = []
    for Y in (X[:, :h + 1], X[:, h:]):
        Yc = Y - Y.mean(1, keepdims=True)
        e = np.clip(np.linalg.eigvalsh(Yc @ Yc.transpose(0, 2, 1)), 0, None)
        pr_half.append(e.sum(1) ** 2 / np.maximum((e ** 2).sum(1), 1e-24))
    bad = v.mean(1) < 1e-6
    out = dict(speed=v.mean(1) / scale, net=net / scale, curv=curv, straight=net / np.maximum(v.sum(1), 1e-12),
               alpha=alpha, pr=pr, depart=dep, speed_cv=v.std(1) / np.maximum(v.mean(1), 1e-12))
    out['pr_late_minus_early'] = pr_half[1] - pr_half[0]
    out['speed_late_over_early'] = v[:, (T - 1) // 2:].mean(1) / np.maximum(v[:, :(T - 1) // 2].mean(1), 1e-12)
    for k in ('curv', 'straight', 'alpha', 'pr', 'depart', 'speed_cv', 'pr_late_minus_early', 'speed_late_over_early'):
        out[k] = np.where(bad, np.nan, out[k])
    out['_v'] = v / scale
    out['_D'] = dr / np.maximum(dr.mean(1, keepdims=True), 1e-12)        # scale-free shape signature
    out['_msd'] = msd / scale ** 2
    return out


def spread(X):
    """Median distance between different clips' mean states."""
    M = np.nanmean(X, 1)
    M = M[np.isfinite(M).all(1)]
    sq = (M ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * M @ M.T, 0))
    return float(np.median(D[np.triu_indices(len(M), 1)]))


def spectrum(X):
    """Share of a trajectory's variance at each temporal frequency (cycles per step, DC removed),
    median over clips. A peak at the same frequency in steps for both time scales means a ripple
    locked to token position; a peak at the same frequency in Hz means one locked to the content."""
    Xc = X - X.mean(1, keepdims=True)
    P = (np.abs(np.fft.rfft(Xc, axis=1)) ** 2).sum(-1)[:, 1:]
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-24)
    return np.nanmedian(P, 0).tolist()


def lag_curvature(X, k):
    d = X[:, k:] - X[:, :-k]
    a, b = d[:, :-k], d[:, k:]
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1))).mean(1)


# ----------------------------------------------------------------- relational tools
def knn_sets(F, k=10):
    sq = (F ** 2).sum(1)
    D = sq[:, None] + sq[None] - 2 * F @ F.T
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, 1)[:, :k]


def mutual_knn(A, B, k=10):
    na, nb = knn_sets(A, k), knn_sets(B, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(na, nb)]))


def rdm(F):
    sq = (F ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * F @ F.T, 0))
    return D[np.triu_indices(len(F), 1)]


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def partial(rab, rap, rbp):
    return (rab - rap * rbp) / np.sqrt(max((1 - rap ** 2) * (1 - rbp ** 2), 1e-12))


def family_nn(F, family, k=5):
    """Share of each clip's k nearest neighbours from its own family (chance about (n_f - 1)/(N - 1))."""
    nn = knn_sets(F, k)
    return float(np.mean([(family[nb] == family[i]).mean() for i, nb in enumerate(nn)]))


# ----------------------------------------------------------------- analyses
def shapes(data):
    """Descriptors per stream, depth and condition, plus multiscale curves."""
    out = {}
    for s in STREAMS:
        if not data.has(s, 'orig'):
            continue
        res = []
        for d in data.depths(s):
            scale = spread(data.X(s, 'orig', d))
            row = {'scale': scale}
            for mode, centre in (('centred', True), ('raw', False)):
                row[mode] = {}
                for cond in ('orig', 'shuf', 'static', 'rev', 'dense'):
                    if not data.has(s, cond) or (cond == 'static' and centre):
                        continue
                    X = data.X(s, cond, d, centre=centre)
                    desc = describe(X, scale)
                    r = {k: boot(v, np.nanmedian) for k, v in desc.items() if not k.startswith('_')}
                    if cond in ('orig', 'dense', 'shuf') or (cond == 'static' and not centre):
                        r['spectrum'] = spectrum(X)
                    if cond in ('orig', 'dense', 'shuf'):
                        r['msd'] = np.nanmedian(desc['_msd'], 0).tolist()
                        r['lag_curv'] = [float(np.nanmedian(lag_curvature(X, k))) for k in (1, 2, 4)
                                         if 3 * k < X.shape[1]]
                    row[mode][cond] = r
            res.append(row)
        out[s] = res
    # pixels pooled to each model's grid: the matched appearance baseline for every curve
    out['pixels_on'] = {}
    for g in ('tubelet', 'latent'):
        scale = spread(data.X('pixels', 'orig', 0, grid=g))
        out['pixels_on'][g] = {}
        for cond in ('orig', 'shuf', 'rev'):
            desc = describe(data.X('pixels', cond, 0, grid=g), scale)
            r = {k: boot(v, np.nanmedian) for k, v in desc.items() if not k.startswith('_')}
            r['msd'] = np.nanmedian(desc['_msd'], 0).tolist()
            r['spectrum'] = spectrum(data.X('pixels', cond, 0, grid=g))
            out['pixels_on'][g][cond] = r
    return out


def arrow(data):
    """Forward versus reversed playback. Pixels and the per-frame vision tower are exactly symmetric
    (a reversed path has the same curvature and straightness), so any asymmetry is the model's."""
    out = {}
    rev = {'vjepa': 'rev32' if data.has('vjepa', 'rev32') else 'rev', 'llm': 'rev', 'gen': 'rev'}
    out['rev_condition'] = rev
    for s in ('pixels@tubelet', 'pixels@latent', 'vjepa', 'llm', 'gen'):
        base, grid = (s.split('@') + [None])[:2]
        if not data.has(base, 'rev'):
            continue
        res = []
        for d in (data.depths(base) if base != 'pixels' else [0]):
            r = rev.get(base, 'rev32' if grid == 'tubelet' else 'rev')
            Xo, Xr = data.X(base, 'orig', d, grid=grid), data.X(base, r, d, grid=grid)
            scale = spread(Xo)
            a, b = describe(Xo, scale), describe(Xr, scale)
            row = {}
            for k in ('curv', 'straight', 'speed'):
                diff = b[k] - a[k]
                row[k] = boot(diff)
                row[k + '_frac_rev_larger'] = float(np.nanmean(diff > 0))
                row[k + '_by_family'] = {f: boot(diff[data.family == f]) for f in data.fams}
            # is the reversed path the forward path played backwards? (0 = the same states)
            Xr_back = Xr[:, ::-1]
            num = np.linalg.norm(Xr_back - Xo, axis=-1).mean(1)
            den = np.linalg.norm(np.diff(Xo, axis=1), axis=-1).sum(1)
            row['rev_mismatch_per_path'] = boot(num / den)
            res.append(row)
        out[s] = res
    return out


def change_subspace(data, k=8):
    """Do unrelated phenomena change along shared directions? Net change per clip (last minus first
    step, minus the static clip's drift), unit length. PCA on all families but one; share of the
    held-out family's change inside the top-k subspace. Baselines: the top-k axes along which clips
    differ (their mean states), a random k-dim subspace (k/D), and shuffled frame order."""
    out = {}
    for s in ('pixels', 'vis', 'vjepa', 'llm', 'gen'):
        if not data.has(s, 'orig'):
            continue
        res = []
        for d in data.depths(s):
            Xo = data.X(s, 'orig', d)
            delta = trend(Xo)
            mean_state = data.X(s, 'orig', d, centre=False).mean(1)
            cap, cap_state, cap_shuf = [], [], []
            dsh = trend(data.X(s, 'shuf', d)) if data.has(s, 'shuf') else None
            for f in data.fams:
                tr, te = data.family != f, data.family == f
                U = np.linalg.svd(delta[tr], full_matrices=False)[2][:k]     # uncentred: shared drift counts
                M = mean_state[tr] - mean_state[tr].mean(0)
                V = np.linalg.svd(M, full_matrices=False)[2][:k]
                cap.append(((delta[te] @ U.T) ** 2).sum(1).mean())
                cap_state.append(((delta[te] @ V.T) ** 2).sum(1).mean())
                if dsh is not None:
                    Us = np.linalg.svd(dsh[tr], full_matrices=False)[2][:k]
                    cap_shuf.append(((dsh[te] @ Us.T) ** 2).sum(1).mean())
            # alignment of changes across unrelated families (mean cosine; 0 = unrelated directions)
            C = delta @ delta.T
            same = data.family[:, None] == data.family[None]
            off = ~np.eye(len(C), dtype=bool)
            res.append(dict(heldout_capture=boot(np.array(cap)), state_axes_capture=boot(np.array(cap_state)),
                            shuffled_capture=boot(np.array(cap_shuf)) if cap_shuf else None,
                            random_capture=k / delta.shape[1],
                            cos_other_family=float(C[~same].mean()), cos_same_family=float(C[same & off].mean())))
        out[s] = res
    return out


def trend(X):
    """Unit direction of each trajectory's least-squares linear trend over time (robust to its endpoints)."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    b = np.einsum('t,ntd->nd', t, X) / (t ** 2).sum()
    return b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)


def change_axes_identity(data, s, d, k=3):
    """After the label-free test: what are the main shared change axes? Correlate each clip's score on
    the top change axes with simple pixel-level changes and list the families at both ends."""
    delta = trend(data.X(s, 'orig', d))
    U = np.linalg.svd(delta, full_matrices=False)[2][:k]
    score = delta @ U.T
    P = np.asarray(data.arr[('pixels', 'orig')][:, 0], np.float64).reshape(data.N, 33, 32, 32, 3) / 255
    lum = P.mean(-1)
    feats = {
        'brightness change': lum[:, -1].mean((1, 2)) - lum[:, 0].mean((1, 2)),
        'contrast change': lum[:, -1].std((1, 2)) - lum[:, 0].std((1, 2)),
        'saturation change': (P[:, -1].max(-1) - P[:, -1].min(-1)).mean((1, 2)) - (P[:, 0].max(-1) - P[:, 0].min(-1)).mean((1, 2)),
        'motion energy': np.abs(np.diff(lum, axis=1)).mean((1, 2, 3)),
        'net pixel change': np.abs(lum[:, -1] - lum[:, 0]).mean((1, 2)),
        'edge change': (np.abs(np.diff(lum[:, -1], axis=1)).mean((1, 2)) - np.abs(np.diff(lum[:, 0], axis=1)).mean((1, 2))),
    }
    out = []
    for j in range(k):
        sc = score[:, j]
        fam_mean = {f: float(sc[data.family == f].mean()) for f in data.fams}
        order = sorted(fam_mean, key=fam_mean.get)
        out.append(dict(corr={n: spearman(sc, v) for n, v in feats.items()},
                        low_families=order[:3], high_families=order[-3:],
                        low_clips=[data.clips[i]['caption'][:90] for i in np.argsort(sc)[:3]],
                        high_clips=[data.clips[i]['caption'][:90] for i in np.argsort(sc)[-3:]]))
    return out


def shape_agreement(data, pick):
    """Do different streams agree on which clips have similarly shaped trajectories, beyond what the
    pixels' trajectory shapes explain? Signature = scale-free distance matrix of the path.
    Also: do shapes group by family (share of 5 nearest neighbours from the same family) compared
    with where the clips are (time-averaged states)? Nulls: shuffled clip pairing, held-out families."""
    sig, pts = {}, {}
    for s, d in pick.items():
        X = data.X(s, 'orig', d)
        sig[s] = describe(X, spread(X))['_D']
        pts[s] = X.mean(1)
        sig[s + '_shuf'] = describe(data.X(s, 'shuf', d), spread(X))['_D'] if data.has(s, 'shuf') else None
    for g in ('tubelet', 'latent'):
        X = data.X('pixels', 'orig', 0, grid=g)
        sig['pixels@' + g] = describe(X, spread(X))['_D']
    pg = {'vjepa': 'pixels@tubelet', 'gen': 'pixels@latent', 'llm': 'pixels', 'vis': 'pixels', 'pixels': 'pixels'}
    z = lambda F: (F - F.mean(0)) / (F.std(0) + 1e-9)
    R = {k: rdm(z(v)) for k, v in sig.items() if v is not None}
    keys = [k for k in pick]
    out = {'family_nn': {}, 'pairs': {}}
    chance = float(np.mean([(data.family == f).sum() - 1 for f in data.family]) / (data.N - 1))
    out['family_nn_chance'] = chance
    for s in keys:
        out['family_nn'][s] = {'trajectory shape': family_nn(z(sig[s]), data.family),
                               'position (mean state)': family_nn(z(pts[s]), data.family)}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            rab = spearman(R[a], R[b])
            # pixel shape on a's grid and b's grid; control for both (take the stronger correction)
            pa, pb = R[pg[a]], R[pg[b]]
            rpa = max(abs(spearman(R[a], pa)), abs(spearman(R[a], pb)))
            rpb = max(abs(spearman(R[b], pa)), abs(spearman(R[b], pb)))
            loo = []
            for f in data.fams:            # leave one family out
                keep = data.family != f
                ra = rdm(z(sig[a][keep]))
                rb = rdm(z(sig[b][keep]))
                loo.append(spearman(ra, rb))
            nulls = []
            for _ in range(20):            # shuffled pairing of clips between the two streams
                p = RNG.permutation(data.N)
                nulls.append(spearman(R[a], rdm(z(sig[b][p]))))
            out['pairs'][f'{a}|{b}'] = dict(rsa=rab, rsa_partial_pixels=partial(rab, rpa, rpb),
                                            rsa_pixels_a=rpa, rsa_pixels_b=rpb,
                                            loo_family=[float(min(loo)), float(max(loo))],
                                            null=[float(np.mean(nulls)), float(np.std(nulls))],
                                            mutual_knn=mutual_knn(z(sig[a]), z(sig[b])),
                                            mutual_knn_points=mutual_knn(z(pts[a]), z(pts[b])))
    return out


def common8(data, s, d):
    """A stream's path on a grid shared by all streams: eight windows of 0.5 s (frames 4k+1..4k+4;
    V-JEPA 2's tubelets 2k, 2k+1 cover frames 4k..4k+3). Removes grid resolution as a cause of agreement."""
    X = data.X(s, 'orig', d)
    if s == 'vjepa':
        return X.reshape(len(X), 8, 2, -1).mean(2)
    if s == 'gen':
        return X[:, 1:]
    return X[:, 1:].reshape(len(X), 8, 4, -1).mean(2)


def shape_agreement_common(data, pick):
    """Shape agreement between every pair of streams with all paths on the same 8-step grid, with the
    pixels' shape on that grid partialled out, leave-one-family-out ranges and a shuffled-pairing null."""
    z = lambda F: (F - F.mean(0)) / (F.std(0) + 1e-9)
    sig = {}
    for s, d in pick.items():
        X = common8(data, s, d)
        sig[s] = describe(X, spread(X))['_D']
    R = {k: rdm(z(v)) for k, v in sig.items()}
    keys = [k for k in pick if k != 'pixels']
    out = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            rab = spearman(R[a], R[b])
            rap, rbp = spearman(R[a], R['pixels']), spearman(R[b], R['pixels'])
            loo = [spearman(rdm(z(sig[a][data.family != f])), rdm(z(sig[b][data.family != f]))) for f in data.fams]
            nulls = [spearman(R[a], rdm(z(sig[b][RNG.permutation(data.N)]))) for _ in range(20)]
            out[f'{a}|{b}'] = dict(rsa=rab, rsa_partial_pixels=partial(rab, rap, rbp), rsa_pixels_a=rap,
                                   rsa_pixels_b=rbp, loo_family=[float(min(loo)), float(max(loo))],
                                   null=[float(np.mean(nulls)), float(np.std(nulls))])
    for a in keys:
        out[f'{a}|pixels'] = dict(rsa=spearman(R[a], R['pixels']))
    # half-samples of clips (their spread matches the full sample's standard error): intervals for every
    # pair's partial agreement and for the differences between pairs
    pairs = [f'{a}|{b}' for i, a in enumerate(keys) for b in keys[i + 1:]]
    sub = {p: [] for p in pairs}
    for _ in range(100):
        idx = np.sort(RNG.choice(data.N, data.N // 2, replace=False))
        Rs = {k: rdm(z(v[idx])) for k, v in sig.items()}
        for p in pairs:
            a, b = p.split('|')
            sub[p].append(partial(spearman(Rs[a], Rs[b]), spearman(Rs[a], Rs['pixels']), spearman(Rs[b], Rs['pixels'])))
    out['subsample_partial'] = {p: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                for p, v in sub.items()}
    diffs = {}
    for i, p in enumerate(pairs):
        for q in pairs[i + 1:]:
            dv = np.array(sub[p]) - np.array(sub[q])
            diffs[f'{p} - {q}'] = [float(dv.mean()), float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
    out['subsample_partial_differences'] = diffs
    return out


def anticipation(data, s, d, maxlag=4):
    """Does a stream's speed through its space lead or lag the pixels' rate of change? Cross-correlation
    of the two speed profiles of each clip (after removing the static clip's speed profile)."""
    X = data.X(s, 'orig', d)
    v = np.linalg.norm(np.diff(X, axis=1), axis=-1)
    P = data.X('pixels', 'orig', 0, grid=GRID[s])
    p = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    zs_ = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    v, p = zs_(v), zs_(p)
    T = v.shape[1]
    cc = {}
    for L in range(-maxlag, maxlag + 1):       # L > 0: the stream changes after the pixels
        if L >= 0:
            cc[L] = (v[:, L:] * p[:, :T - L]).mean(1)
        else:
            cc[L] = (v[:, :T + L] * p[:, -L:]).mean(1)
    M = np.stack([cc[L] for L in sorted(cc)], 1)
    lags = np.array(sorted(cc))
    best = lags[np.nanargmax(M, 1)]
    return dict(lags=lags.tolist(), mean_cc=np.nanmean(M, 0).tolist(), best_lag=boot(best.astype(float)),
                step_seconds=DT[GRID[s]])


def imagined(data):
    """The generator imagines latent frames 5-8 (pixel frames 17-32) from frames 0-16, twice (seeds 1, 2).
    Compare the imagined change with the real change of the same clip, in four spaces:
      gen_internal  generator tokens while imagining (denoising steps 0, 10, 19) vs the generator observing
                    the real clip (all frames clean)
      gen           the generator observing the decoded imagined video vs the VAE-reconstructed real one
      vjepa, llm    V-JEPA 2 / the reasoner watching the imagined video vs the reconstructed real one
    Change = future states minus the last given state. Nulls: the same clip's imagined change against
    other clips' real change (shuffled pairs); ceiling: the two seeds against each other.
    Mean reversion: a future that merely drifts back towards the average clip points along minus the last
    given state. `reversion_baseline` is how well that alone matches the real change; `match_beyond_reversion`
    is the match after projecting that direction out of both changes.
    Many imagined futures cut to a new scene (pixel continuity with the last given frame, `continuity.npy`):
    every comparison is also split into clips whose two imagined futures both stay continuous and the rest."""
    spaces = {'gen': (range(5, 9), 4), 'vjepa': (range(9, 16), 7), 'llm': (range(17, 33), 16)}
    out = {}
    cont = None
    if os.path.exists(f'{data.pack}/continuity.npy'):
        c = np.load(f'{data.pack}/continuity.npy').mean(-1)             # (N, [real, imag1, imag2])
        cont = (c[:, 1] >= 0.5) & (c[:, 2] >= 0.5)
        out['continuity'] = dict(real_median=float(np.median(c[:, 0])), imag_median=float(np.median(c[:, 1:])),
                                 share_continuous=float(cont.mean()),
                                 share_broken_below_0_3=float(np.mean(c[:, 1:] < 0.3)),
                                 real_below_0_3=float(np.mean(c[:, 0] < 0.3)))

    def compare(R, I1, I2, fut, last, split=True):
        dR = R[:, fut] - R[:, [last]]
        d1 = I1[:, fut] - I1[:, [last]]
        d2 = I2[:, fut] - I2[:, [last]]
        flat = lambda a: a.reshape(len(a), -1)
        nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        r, a1, a2 = nrm(flat(dR)), nrm(flat(d1)), nrm(flat(d2))
        u = nrm(flat(np.repeat(-R[:, [last]], len(fut), 1)))               # pure mean reversion
        ok = np.isfinite(r).all(1) & np.isfinite(a1).all(1) & np.isfinite(a2).all(1) & np.isfinite(u).all(1)
        r, a1, a2, u = r[ok], a1[ok], a2[ok], u[ok]
        fam = data.family[ok]
        proj = lambda a: nrm(a - (a * u).sum(1, keepdims=True) * u)
        rp, p1, p2 = proj(r), proj(a1), proj(a2)
        beyond = 0.5 * ((p1 * rp).sum(1) + (p2 * rp).sum(1))
        reversion = (u * r).sum(1)
        match = 0.5 * ((a1 * r).sum(1) + (a2 * r).sum(1))
        extra = {}
        if split and cont is not None:
            for name, sel in (('continuous', cont[ok]), ('broken', ~cont[ok])):
                extra[name] = dict(n=int(sel.sum()), match=boot(match[sel]), beyond=boot(beyond[sel]),
                                   seed=boot(((a1 * a2).sum(1))[sel]), reversion=boot(reversion[sel]))
        C = 0.5 * (a1 @ r.T + a2 @ r.T)
        off = ~np.eye(len(C), dtype=bool)
        same = (fam[:, None] == fam[None]) & off
        other_same_fam = np.array([C[i, same[i]].mean() if same[i].any() else np.nan for i in range(len(C))])
        other = np.array([C[i, off[i]].mean() for i in range(len(C))])
        seeds = (a1 * a2).sum(1)
        sp = lambda a: np.linalg.norm(flat(a), axis=1)
        speed = 0.5 * (sp(d1) + sp(d2))[ok] / sp(dR)[ok]
        # rank of the matching clip among all real changes (0 = best match; 0.5 = chance)
        rk = np.array([(C[i] > C[i, i]).sum() / (len(C) - 1) for i in range(len(C))])
        Cb = 0.5 * (p1 @ rp.T + p2 @ rp.T)
        rkb = np.array([(Cb[i] > Cb[i, i]).sum() / (len(Cb) - 1) for i in range(len(Cb))])
        return dict(match=boot(match), other_clips=boot(other), same_family_other_clips=boot(other_same_fam),
                    excess_over_other=boot(match - other), seed_agreement=boot(seeds),
                    match_rank=boot(rk), speed_ratio=boot(speed, np.nanmedian),
                    reversion_baseline=boot(reversion), match_beyond_reversion=boot(beyond),
                    match_rank_beyond_reversion=boot(rkb),
                    seed_beyond_reversion=boot((p1 * p2).sum(1)),
                    match_by_family={f: float(np.nanmean(match[fam == f])) for f in data.fams},
                    seed_by_family={f: float(np.nanmean(seeds[fam == f])) for f in data.fams}, **extra)

    for s, (fut, last) in spaces.items():
        if not (data.has(s, 'recon') and data.has(s, 'imag1')):
            continue
        res = []
        for d in data.depths(s):
            R, I1, I2 = (data.X(s, c, d) for c in ('recon', 'imag1', 'imag2'))
            row = compare(R, I1, I2, list(fut), last)
            R, I1, I2 = (data.X(s, c, d, centre=False) for c in ('recon', 'imag1', 'imag2'))
            row['raw'] = compare(R, I1, I2, list(fut), last, split=False)   # with the change common to all clips
            res.append(row)
        out[s] = res
    if data.has('imag', 's1') and data.has('gen', 'orig'):
        res = []
        for d in range(data.arr[('gen', 'orig')].shape[1]):
            R = data.X('gen', 'orig', d)
            mu, sd = data.norm[('gen', d, None)]
            row = {}
            for k, step in enumerate((0, 10, 19)):
                I1 = (np.asarray(data.arr[('imag', 's1')][:, k, d], np.float64) - mu) / sd
                I2 = (np.asarray(data.arr[('imag', 's2')][:, k, d], np.float64) - mu) / sd
                I1, I2 = I1 - np.nanmean(I1, 0, keepdims=True), I2 - np.nanmean(I2, 0, keepdims=True)
                row[f'step{step}'] = compare(R, I1, I2, [5, 6, 7, 8], 4)
            res.append(row)
        out['gen_internal'] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', default='pack')
    ap.add_argument('--clips', default='data/e02_clips.json')
    ap.add_argument('--out', default='results/e02')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = Data(a.pack, a.clips)
    m = {'n_clips': data.N, 'families': {f: int((data.family == f).sum()) for f in data.fams}}
    print('shapes', flush=True)
    m['shapes'] = shapes(data)
    print('arrow', flush=True)
    m['arrow'] = arrow(data)
    print('change subspace', flush=True)
    m['change'] = change_subspace(data)
    pick = {s: d for s, d in {'vis': 3, 'vjepa': 6, 'llm': 4, 'gen': 4, 'pixels': 0}.items() if data.has(s, 'orig')}
    m['pick'] = pick
    m['change_axes'] = {s: change_axes_identity(data, s, d) for s, d in pick.items() if s != 'pixels'}
    print('shape agreement', flush=True)
    m['shape_agreement'] = shape_agreement(data, pick)
    m['shape_agreement_common_grid'] = shape_agreement_common(data, pick)
    m['anticipation'] = {s: [anticipation(data, s, d) for d in data.depths(s)]
                         for s in ('vis', 'vjepa', 'llm', 'gen') if data.has(s, 'orig')}
    print('imagined', flush=True)
    m['imagined'] = imagined(data)
    with open(f'{a.out}/metrics.json', 'w') as fh:
        json.dump(m, fh)
    print('done')


if __name__ == '__main__':
    main()
