"""Figure for the up/down controls: python -m hg.figures_updown --res results/updown.json --out docs/figures"""
import argparse, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POS = {'base': ('left', 'right'), 'seed1': ('left', 'right'), 'swap': ('right', 'left'), 'rot': ('top', 'bottom')}
TITLE = {'base': 'red left, blue right', 'seed1': 'same, noise seed 1', 'swap': 'red right, blue left',
         'rot': 'turned 90°: red top, blue bottom'}
ROWS = [('cos_llm_video', 'Cosmos reasoner (describes)'), ('cos_gen_imag', 'Cosmos generator, imagined frames')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results/updown.json')
    ap.add_argument('--out', default='docs/figures')
    a = ap.parse_args()
    R = json.load(open(a.res))
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6), sharey='row')
    for r, (s, name) in enumerate(ROWS):
        for c, cond in enumerate(['base', 'seed1', 'swap', 'rot']):
            ax = axs[r, c]
            if r == 0:
                ax.set_title(TITLE[cond], fontsize=9)
            if s not in R[cond]:
                ax.axis('off'); ax.text(0.5, 0.5, 'generator only', ha='center', transform=ax.transAxes, color='0.5'); continue
            sh = {k: 100 * v[-1] for k, v in R[cond][s]['shares'].items()}
            p_red, p_blue = POS[cond]
            x = np.arange(2)
            ax.bar(x - 0.2, [sh['red_h'], sh['blue_h']], 0.38, color='#9aa3b5', label='horizontal motion')
            ax.bar(x + 0.2, [sh['red_v'], sh['blue_v']], 0.38, color='#4c6ef5', label='vertical motion')
            ax.set_xticks(x, [f'red ({p_red})', f'blue ({p_blue})'], fontsize=8)
            ax.axhline(100 * R[cond][s]['null'][-1], color='k', lw=0.6, ls=':')
            if c == 0:
                ax.set_ylabel(f'{name}\n% variance, last layer', fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f'{a.out}/updown_controls.png', dpi=130)
    print('wrote', f'{a.out}/updown_controls.png')


if __name__ == '__main__':
    main()
