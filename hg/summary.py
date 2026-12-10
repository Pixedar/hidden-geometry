"""Markdown summary of results/metrics.json: the best layer of each stream for each measurement.

    python -m hg.summary --res results > results/summary.md
"""
import argparse
import json

import numpy as np

ROWS = [
    ('direction', 'dir_r2', 'max', 'Direction of motion, R² (unseen background)'),
    ('direction', 'dir_err', 'min', 'Direction, mean angular error (°)'),
    ('direction', 'axis_r2', 'max', 'Axis of motion, R² (unseen background)'),
    ('direction', 'bg_acc', 'min', 'Background accuracy (lowest layer value)'),
    ('direction', 'loop', 'max', 'Direction loop, H₁ lifetime / diameter'),
    ('torus', 't1_r2', 'max', 'Red ball θ₁, R² (unseen blue directions)'),
    ('torus', 't2_r2', 'max', 'Blue ball θ₂, R² (unseen red directions)'),
    ('torus', 'separable', 'max', 'Additive share f(θ₁)+g(θ₂)'),
    ('gravity', 'g_r2', 'max', 'Gravity g, R² (unseen launches)'),
    ('gravity', 'e_r2', 'max', 'Bounciness e, R² (unseen launches)'),
    ('gravity', 'arrow_acc', 'max', 'Arrow of time, accuracy (unseen launches)'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results')
    a = ap.parse_args()
    m = json.load(open(f'{a.res}/metrics.json'))
    names = dict(m['streams'], pixels='raw pixels', trajectory='true ball positions')
    keys = [k for k in names if k in m['direction']]
    print('| measurement | ' + ' | '.join(names[k] for k in keys) + ' |')
    print('|---|' + '---|' * len(keys))
    for world, metric, how, label in ROWS:
        cells = []
        for k in keys:
            if k not in m[world]:
                cells.append('')
                continue
            y = np.array([d[metric] for d in m[world][k]], float)
            i = int(np.nanargmax(y) if how == 'max' else np.nanargmin(y))
            fmt = '{:.0f}' if metric.endswith('err') else '{:.2f}'
            cells.append(fmt.format(y[i]) + (f' (L{i})' if len(y) > 1 else ''))
        print(f'| {label} | ' + ' | '.join(cells) + ' |')
    v = {w: m[w].get('verbal') for w in ('direction', 'torus', 'gravity')}
    if v['direction']:
        print(f"\nCosmos 3 reasoner, spoken answer (final layer): direction error "
              f"{v['direction']['say_err'][-1]:.0f}°; arrow of time accuracy {v['gravity']['say_acc'][-1]:.2f} "
              f"(says 'forward' with mean p = {v['gravity']['say_p_forward'][-1]:.2f}); "
              f"red-ball direction error {v['torus']['say_err'][-1]:.0f}° "
              f"(vs. blue ball {v['torus']['say_err_other'][-1]:.0f}°).")


if __name__ == '__main__':
    main()
