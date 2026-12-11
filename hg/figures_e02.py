"""E02 figures from results/e02/metrics.json.

    python -m hg.figures_e02 --res results/e02 --out docs/figures
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COL = {'pixels': '#000000', 'vis': '#9A9A9A', 'vjepa': '#3B6FB6', 'llm': '#E08A3C', 'gen': '#3E9E5F'}
NAME = {'pixels': 'raw pixels', 'vis': 'Cosmos vision tower (per frame)', 'vjepa': 'V-JEPA 2 encoder',
        'llm': 'Cosmos reasoner (video tokens)', 'gen': 'Cosmos generator (latent frames)'}
GRID = {'vis': 'frame', 'llm': 'frame', 'vjepa': 'tubelet', 'gen': 'latent'}
DT = {'frame': 0.125, 'tubelet': 0.25, 'latent': 0.5}
PIXLS = {'frame': '--', 'tubelet': '-.', 'latent': ':'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'figure.dpi': 130, 'savefig.bbox': 'tight'})
MODELS = ['vis', 'vjepa', 'llm', 'gen']


def depth(n):
    return np.linspace(0, 1, n)


def pix(m, grid, cond, metric, mode='centred'):
    if grid == 'frame':
        return m['shapes']['pixels'][0][mode][cond][metric][0]
    return m['shapes']['pixels_on'][grid][cond][metric][0]


def fig_shapes(m, out):
    S = m['shapes']
    mets = [('curv', 'Turning angle per step (°)\n90° = unrelated successive steps'),
            ('straight', 'Straightness\n(net displacement / path length)'),
            ('alpha', 'MSD exponent α\n(2 ballistic, 1 diffusive, 0 confined)'),
            ('pr', 'Path dimension\n(participation ratio)')]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (k, title) in zip(ax, mets):
        for s in MODELS:
            if s not in S:
                continue
            y = np.array([r['centred']['orig'][k] for r in S[s]])
            x = depth(len(y))
            a.plot(x, y[:, 0], color=COL[s], lw=1.8, label=NAME[s], marker='o', ms=3)
            a.fill_between(x, y[:, 1], y[:, 2], color=COL[s], alpha=0.15, lw=0)
            if 'shuf' in S[s][0]['centred']:
                ys = np.array([r['centred']['shuf'][k][0] for r in S[s]])
                a.plot(x, ys, color=COL[s], lw=1, ls=(0, (1, 2)))
        for g, ls in PIXLS.items():
            a.axhline(pix(m, g, 'orig', k), color='k', lw=0.9, ls=ls, label=f'pixels on the {g} grid')
        a.set_title(title)
        a.set_xlabel('relative depth')
    ax[0].axhline(120, color='0.6', lw=0.6)
    ax[0].text(0.0, 121, 'independent points: 120°', fontsize=7, color='0.4')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle('Shape of every clip\'s path through each stream (median over 160 clips, 95 % interval; '
                 'dotted: the same frames shuffled)', y=1.04)
    fig.savefig(f'{out}/e02_shapes.png')
    plt.close(fig)


def fig_arrow(m, out):
    A = m['arrow']
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={'width_ratios': [1, 1.6]})
    for s in ('vjepa', 'llm', 'gen'):
        if s not in A:
            continue
        y = np.array([r['curv'] for r in A[s]])
        x = depth(len(y))
        ax[0].plot(x, y[:, 0], color=COL[s], lw=1.8, marker='o', ms=3, label=NAME[s])
        ax[0].fill_between(x, y[:, 1], y[:, 2], color=COL[s], alpha=0.18, lw=0)
    for s, ls in (('pixels@tubelet', '-.'), ('pixels@latent', ':')):
        if s in A:
            ax[0].axhline(A[s][0]['curv'][0], color='k', ls=ls, lw=0.9, label=s.replace('@', ' on the ') + ' grid')
    ax[0].axhline(0, color='0.5', lw=0.6)
    ax[0].set_xlabel('relative depth')
    ax[0].set_ylabel('turning angle, reversed − forward (°)')
    ax[0].set_title('Is the path through a stream shaped by the arrow of time?\n'
                    '(> 0: playing the clip backwards bends the path more)')
    ax[0].legend(fontsize=7, frameon=False)
    s, d = 'llm', len(A['llm']) - 1
    fam = A[s][d]['curv_by_family']
    names = sorted(fam, key=lambda f: fam[f][0])
    v = np.array([fam[f] for f in names])
    ax[1].bar(range(len(names)), v[:, 0], color=COL[s], alpha=0.8)
    ax[1].errorbar(range(len(names)), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', color='k', lw=0.8)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=40, ha='right')
    ax[1].axhline(0, color='0.5', lw=0.6)
    ax[1].set_title(f'By scene family: {NAME[s]}, last layer (labels used only here)')
    fig.savefig(f'{out}/e02_arrow_of_time.png')
    plt.close(fig)


def fig_imagined(m, out):
    I = m['imagined']
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.8))
    styles = (('match', '-', 'imagined vs real change, same clip'),
              ('reversion_baseline', '--', 'baseline: drift back to the average clip'),
              ('match_beyond_reversion', ':', 'imagined vs real, that drift projected out'))
    for s in ('gen', 'vjepa', 'llm'):
        if s not in I:
            continue
        x = depth(len(I[s]))
        for key, ls, lab in styles:
            y = np.array([r[key] for r in I[s]])
            ax[0].plot(x, y[:, 0], color=COL[s], ls=ls, lw=1.6)
            if key != 'reversion_baseline':
                ax[0].fill_between(x, y[:, 1], y[:, 2], color=COL[s], alpha=0.12, lw=0)
        y = np.array([r['seed_beyond_reversion'] for r in I[s]])
        ax[1].plot(x, y[:, 0], color=COL[s], lw=1.6, label=NAME[s])
        y = np.array([r['speed_ratio'] for r in I[s]])
        ax[3].plot(x, y[:, 0], color=COL[s], lw=1.6, marker='o', ms=3, label=NAME[s])
        ax[3].fill_between(x, y[:, 1], y[:, 2], color=COL[s], alpha=0.15, lw=0)
    for key, ls, lab in styles:
        ax[0].plot([], [], color='0.3', ls=ls, label=lab)
    ax[0].set_title('Does the imagined change point where the real one does?\n'
                    'cosine of (future − last given state); other clips give 0.00')
    ax[0].set_xlabel('relative depth of the watching stream')
    ax[0].axhline(0, color='0.5', lw=0.6)
    ax[0].legend(fontsize=6.5, frameon=False, loc='upper right')
    ax[1].set_title('Two noise seeds against each other\n(drift projected out)')
    ax[1].set_xlabel('relative depth')
    ax[1].axhline(0, color='0.5', lw=0.6)
    ax[1].legend(fontsize=6.5, frameon=False)
    names, cont, brok = [], [], []
    for s in ('gen', 'vjepa', 'llm'):
        if s in I and 'continuous' in I[s][0]:
            names.append(NAME[s].split(' (')[0])
            cont.append(np.median([r['continuous']['beyond'][0] for r in I[s]]))
            brok.append(np.median([r['broken']['beyond'][0] for r in I[s]]))
    if names:
        xx = np.arange(len(names))
        ax[2].bar(xx - 0.18, cont, 0.36, color='#4C8C4A', label='both imagined futures continue the scene')
        ax[2].bar(xx + 0.18, brok, 0.36, color='#B05A3C', label='at least one cuts to a new scene')
        ax[2].set_xticks(xx)
        ax[2].set_xticklabels(names, fontsize=7.5)
        ax[2].axhline(0, color='0.5', lw=0.6)
        ax[2].legend(fontsize=6.5, frameon=False)
        c = I.get('continuity', {})
        ax[2].set_title('Match beyond the drift, by scene continuity\n'
                        f'({c.get("share_continuous", float("nan")):.0%} of clips continuous; median over depths)')
    ax[3].axhline(1, color='0.5', lw=0.6)
    ax[3].set_title('How far the imagined future moves\n(size of imagined change / real change)')
    ax[3].set_xlabel('relative depth')
    fig.savefig(f'{out}/e02_imagined.png')
    plt.close(fig)


def fig_structure(m, out):
    C, S = m['change'], m['shapes']
    pick = m['pick']
    fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
    for s in MODELS:
        if s not in C:
            continue
        x = depth(len(C[s]))
        y = np.array([r['heldout_capture'] for r in C[s]])
        ax[0].plot(x, y[:, 0], color=COL[s], lw=1.8, marker='o', ms=3, label=NAME[s])
        ax[0].fill_between(x, y[:, 1], y[:, 2], color=COL[s], alpha=0.15, lw=0)
        if C[s][0]['shuffled_capture']:
            ax[0].plot(x, [r['shuffled_capture'][0] for r in C[s]], color=COL[s], lw=1, ls=(0, (1, 2)))
        ax[0].plot(x, [r['state_axes_capture'][0] for r in C[s]], color=COL[s], lw=1, ls='--')
    ax[0].axhline(C['pixels'][0]['heldout_capture'][0], color='k', lw=0.9, ls='--', label='raw pixels')
    ax[0].set_title('Held-out family: change inside 8 change axes of the rest\n'
                    '(dotted: shuffled frames; dashed: axes where clips differ)', fontsize=9)
    ax[0].set_xlabel('relative depth')
    ax[0].set_ylabel('share of the change direction')
    ax[0].legend(fontsize=6.5, frameon=False)
    for s in ['pixels'] + MODELS[1:]:
        d = pick.get(s, 0)
        row = S[s][d]['centred']
        g = GRID.get(s, 'frame')
        for cond, ls in (('orig', '-'), ('dense', '--')):
            spec = np.array(row[cond]['spectrum'])
            T = 2 * len(spec) if g != 'frame' else 33
            freq = np.arange(1, len(spec) + 1) / T / (DT[g] * (0.5 if cond == 'dense' else 1))
            ax[1].plot(freq, spec, color=COL[s], ls=ls, lw=1.5, label=f'{NAME[s]}' if cond == 'orig' else None)
            msd = np.array(row[cond]['msd'])
            tau = np.arange(1, len(msd) + 1) * DT[g] * (0.5 if cond == 'dense' else 1)
            ax[2].loglog(tau, msd / msd[0], color=COL[s], ls=ls, lw=1.5, label=NAME[s] if cond == 'orig' else None)
    ax[1].set_xlabel('temporal frequency (Hz)')
    ax[1].set_ylabel('share of path variance')
    ax[1].set_title('Temporal spectrum of the paths (solid 8 fps, dashed 16 fps)\n'
                    'a peak that moves with the frame rate is locked to token position')
    ax[1].legend(fontsize=6.5, frameon=False)
    ax[2].set_xlabel('time lag (s)')
    ax[2].set_ylabel('mean squared displacement / first lag')
    ax[2].set_title('Multiscale: displacement against lag\n(solid 4 s at 8 fps, dashed 2 s at 16 fps)')
    fig.savefig(f'{out}/e02_change_and_scale.png')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results/e02')
    ap.add_argument('--out', default='docs/figures')
    a = ap.parse_args()
    m = json.load(open(f'{a.res}/metrics.json'))
    fig_shapes(m, a.out)
    fig_arrow(m, a.out)
    if m.get('imagined'):
        fig_imagined(m, a.out)
    fig_structure(m, a.out)


if __name__ == '__main__':
    main()
