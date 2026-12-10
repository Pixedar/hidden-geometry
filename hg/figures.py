"""Figures from results/metrics.json and results/viewer.json.

    python -m hg.figures --res results --out docs/figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COL = {'vjepa_enc': '#3B6FB6', 'cos_vis': '#9A9A9A', 'cos_llm_video': '#E08A3C',
       'cos_llm_last': '#C9453E', 'cos_gen_obs': '#3E9E5F', 'cos_gen_imag': '#7E5BB8'}
SHORT = {'vjepa_enc': 'V-JEPA 2 encoder', 'cos_vis': 'Cosmos vision tower',
         'cos_llm_video': 'Cosmos reasoner (video tokens)', 'cos_llm_last': 'Cosmos reasoner (answer pos.)',
         'cos_gen_obs': 'Cosmos generator (given frames)', 'cos_gen_imag': 'Cosmos generator (imagined frames)'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'figure.dpi': 130, 'savefig.bbox': 'tight'})


def depth(n):
    return np.linspace(0, 1, n)


def series(res, key, metric):
    return np.array([d[metric] for d in res[key]], dtype=float)


def streams(res):
    return [k for k in COL if k in res]


def baseline_lines(ax, res, metric):
    for b, ls in (('pixels', '--'), ('trajectory', ':')):
        if b in res:
            ax.axhline(res[b][0][metric], color='k', ls=ls, lw=1, label=f'{b} baseline')


def profile(ax, res, metric, title, ylabel, base=True, ylim=None):
    for k in streams(res):
        y = series(res, k, metric)
        ax.plot(depth(len(y)), y, color=COL[k], lw=1.8, label=SHORT[k])
    if base:
        baseline_lines(ax, res, metric)
    ax.set_title(title)
    ax.set_xlabel('relative depth (input → output)')
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)


def fig_direction(m, out):
    r = m['direction']
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    profile(ax[0], r, 'dir_r2', 'Direction of motion (needs the arrow of time)', 'R² on an unseen background', ylim=(-0.1, 1))
    profile(ax[1], r, 'axis_r2', 'Axis of motion (visible in a still image)', 'R² on an unseen background', ylim=(-0.1, 1))
    profile(ax[2], r, 'bg_acc', 'Background (appearance)', 'accuracy, unseen directions', ylim=(0, 1.02))
    profile(ax[3], r, 'id', 'Intrinsic dimension (TwoNN)', 'dimension', base=False)
    ax[0].legend(fontsize=7, frameon=False, loc='lower right')
    fig.savefig(f'{out}/direction_profiles.png')
    plt.close(fig)


def fig_loops(m, v, out, fracs=(0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    ks = [k for k in COL if k in v['direction']]
    th = np.arange(24) * 15
    fig, ax = plt.subplots(len(ks), len(fracs), figsize=(2.0 * len(fracs), 2.0 * len(ks)))
    for i, k in enumerate(ks):
        L = len(v['direction'][k])
        for j, f in enumerate(fracs):
            l = int(round(f * (L - 1)))
            P = np.array(v['direction'][k][l])[:, :2]
            a = ax[i, j]
            Q = np.vstack([P, P[:1]])
            a.plot(Q[:, 0], Q[:, 1], color='0.75', lw=0.8, zorder=1)
            a.scatter(P[:, 0], P[:, 1], c=th, cmap='hsv', vmin=0, vmax=360, s=22, zorder=2, edgecolor='none')
            a.set_xticks([]); a.set_yticks([]); a.set_aspect('equal', 'datalim')
            for s in a.spines.values():
                s.set_visible(False)
            h = m['direction'][k][l]['harmonics']
            a.set_title(f'layer {l}  ·  k1 {h[0]:.2f}  k2 {h[1]:.2f}', fontsize=7)
            if j == 0:
                a.set_ylabel(SHORT[k].replace(' (', '\n('), fontsize=8, color=COL[k])
    fig.suptitle('Motion direction inside each model: mean activity for each of 24 directions '
                 '(hue = direction), first two principal components', y=0.995)
    fig.savefig(f'{out}/direction_loops.png')
    plt.close(fig)


def fig_harmonics(m, out):
    r = m['direction']
    ks = streams(r)
    fig, ax = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 2.6), sharey=True)
    for a, k in zip(np.atleast_1d(ax), ks):
        H = np.array([d['harmonics'] for d in r[k]]).T          # (harmonic, layer)
        im = a.imshow(H, aspect='auto', origin='lower', cmap='magma', vmin=0, vmax=1,
                      extent=(-0.5, H.shape[1] - 0.5, 0.5, H.shape[0] + 0.5))
        a.set_title(SHORT[k], fontsize=8, color=COL[k])
        a.set_xlabel('layer')
    np.atleast_1d(ax)[0].set_ylabel('harmonic k of direction')
    fig.colorbar(im, ax=ax, shrink=0.8, label='share of direction variance')
    fig.suptitle('How the direction loop winds: k=1 one turn per 360° (direction), '
                 'k=2 two turns (axis only), higher k = folded loop', y=1.04)
    fig.savefig(f'{out}/direction_harmonics.png')
    plt.close(fig)


def fig_torus(m, v, out):
    r = m['torus']
    ks = streams(r)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for k in ks:
        y = np.minimum(series(r, k, 't1_r2'), series(r, k, 't2_r2'))
        ax[0].plot(depth(len(y)), y, color=COL[k], lw=1.8, label=SHORT[k])
    ax[0].set_title('Both directions readable\n(worse ball, R² on unseen directions of the other)')
    ax[0].set_xlabel('relative depth'); ax[0].set_ylim(-0.1, 1.02)
    ax[0].legend(fontsize=6.5, frameon=False, loc='lower right')
    profile(ax[1], r, 'separable', 'Separate or bound? Share of activity that is\nf(θ₁) + g(θ₂); the rest binds the two balls',
            'share of variance', base=False, ylim=(0, 1.02))
    ids = {k: [d['id'] if 0 < d['id'] < 100 else np.nan for d in r[k]] for k in ks}
    for k in ks:
        ax[2].plot(depth(len(ids[k])), ids[k], color=COL[k], lw=1.8)
    ax[2].axhline(2, color='k', lw=0.8, ls=':')
    ax[2].set_title('Intrinsic dimension (TwoNN)\nthe world itself has 2 (dotted)')
    ax[2].set_xlabel('relative depth'); ax[2].set_ylabel('dimension')
    fig.suptitle('Two balls moving in independent directions', y=1.04)
    fig.savefig(f'{out}/torus.png')
    plt.close(fig)


def fig_physics(m, out):
    r = m['gravity']
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    profile(ax[0], r, 'g_r2', 'Gravity g (invisible in any frame)', 'R², unseen launches', ylim=(-0.1, 1))
    profile(ax[1], r, 'e_r2', 'Bounciness e (restitution)', 'R², unseen launches', ylim=(-0.1, 1))
    profile(ax[2], r, 'arrow_acc', 'Arrow of time: forward vs reversed bounce', 'accuracy, unseen launches', ylim=(0.4, 1.02))
    ax[2].axhline(0.5, color='0.6', lw=0.8)
    ax[0].legend(fontsize=7, frameon=False, loc='upper left')
    fig.savefig(f'{out}/hidden_physics.png')
    plt.close(fig)


def fig_say_vs_know(m, out):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    d = m['direction']
    if 'verbal' in d:
        x = depth(len(d['verbal']['say_err']))
        ax[0].plot(x, d['verbal']['say_err'], color='k', lw=2, label='what it would say (logit lens)')
        for k in ('cos_llm_last', 'cos_llm_video'):
            ax[0].plot(x, series(d, k, 'dir_err'), color=COL[k], lw=1.8, label=f'linear readout: {SHORT[k]}')
        ax[0].axhline(90, color='0.6', lw=0.8)
        ax[0].set_title('Direction: saying vs. knowing'); ax[0].set_ylabel('mean angular error (°)')
        ax[0].set_xlabel('relative depth of Cosmos reasoner'); ax[0].legend(fontsize=7, frameon=False)
    g = m['gravity']
    if 'verbal' in g:
        x = depth(len(g['verbal']['say_acc']))
        ax[1].plot(x, g['verbal']['say_acc'], color='k', lw=2, label='what it would say')
        for k in ('cos_llm_last', 'cos_llm_video'):
            ax[1].plot(x, series(g, k, 'arrow_acc'), color=COL[k], lw=1.8, label=f'linear readout: {SHORT[k]}')
        ax[1].axhline(0.5, color='0.6', lw=0.8)
        ax[1].set_title('Arrow of time: saying vs. knowing'); ax[1].set_ylabel('accuracy')
        ax[1].set_xlabel('relative depth of Cosmos reasoner'); ax[1].legend(fontsize=7, frameon=False)
    t = m['torus']
    if 'verbal' in t:
        x = depth(len(t['verbal']['say_err']))
        ax[2].plot(x, t['verbal']['say_err'], color=COL['cos_llm_last'], lw=2, label='error vs. the red ball (asked)')
        ax[2].plot(x, t['verbal']['say_err_other'], color=COL['vjepa_enc'], lw=2, label='error vs. the blue ball')
        ax[2].axhline(90, color='0.6', lw=0.8)
        ax[2].set_title('Binding: whose direction is reported?'); ax[2].set_ylabel('mean angular error (°)')
        ax[2].set_xlabel('relative depth of Cosmos reasoner'); ax[2].legend(fontsize=7, frameon=False)
    fig.savefig(f'{out}/saying_vs_knowing.png')
    plt.close(fig)


def fig_cka(m, out):
    c = m['direction'].get('cka', {})
    pairs = [p for p in ('vjepa_enc|cos_gen_obs', 'vjepa_enc|cos_llm_video', 'cos_vis|cos_llm_video',
                         'cos_llm_video|cos_gen_obs') if p in c]
    if not pairs:
        return
    fig, ax = plt.subplots(1, len(pairs), figsize=(3.6 * len(pairs), 3.2))
    for a, p in zip(np.atleast_1d(ax), pairs):
        x, y = p.split('|')
        im = a.imshow(np.array(c[p]), origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=1)
        a.set_ylabel(f'{SHORT[x]} layer', fontsize=7); a.set_xlabel(f'{SHORT[y]} layer', fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label='linear CKA')
    fig.suptitle('Do two streams give the 24 directions the same shape? Linear CKA of the direction means '
                 '(appearance averaged out)', y=1.02)
    fig.savefig(f'{out}/cross_model_cka.png')
    plt.close(fig)


def fig_convergence(m, out):
    c = m.get('convergence', {})
    if not c:
        return
    titles = {'cos_llm_video|cos_gen_obs': 'describing vs. simulating\n(Cosmos reasoner vs. generator)',
              'vjepa_enc|cos_llm_video': 'two minds\n(V-JEPA 2 vs. Cosmos reasoner)',
              'vjepa_enc|cos_gen_obs': 'two minds\n(V-JEPA 2 vs. Cosmos generator)',
              'cos_vis|cos_llm_video': 'perceiving vs. reasoning\n(Cosmos vision vs. reasoner)'}
    pairs = [p for p in titles if p in c]
    fig, ax = plt.subplots(1, len(pairs), figsize=(3.7 * len(pairs), 3.4))
    vmax = max(np.max(c[p]) for p in pairs)
    for a, p in zip(np.atleast_1d(ax), pairs):
        x, y = p.split('|')
        im = a.imshow(np.array(c[p]), origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=vmax)
        a.set_title(titles[p], fontsize=9)
        a.set_ylabel(f'{SHORT[x]} layer', fontsize=7); a.set_xlabel(f'{SHORT[y]} layer', fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label='shared nearest neighbours (k=10)')
    fig.suptitle('Where do different ways of knowing the same clips agree? Mutual nearest-neighbour '
                 'agreement for every pair of layers (chance ≈ 0.03)', y=1.04)
    fig.savefig(f'{out}/convergence.png')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results')
    ap.add_argument('--out', default='docs/figures')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = json.load(open(f'{a.res}/metrics.json'))
    v = json.load(open(f'{a.res}/viewer.json'))
    fig_direction(m, a.out)
    fig_loops(m, v, a.out)
    fig_harmonics(m, a.out)
    fig_torus(m, v, a.out)
    fig_physics(m, a.out)
    fig_say_vs_know(m, a.out)
    fig_cka(m, a.out)
    fig_convergence(m, a.out)
    print('figures in', a.out)


if __name__ == '__main__':
    main()
