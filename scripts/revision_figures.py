"""Revision figures drawn from measured results (same style as make_figures.py)."""
from pathlib import Path
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from pufusion.core import Evidence, Link
from pufusion.baselines import all_scores

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .8, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': .6, 'savefig.dpi': 300})
OUT = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
C = {'mean': '#444444', 'fixed_partition': '#E69F00', 'envelope_b1': '#0072B2'}


def save(fig, name):
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def copy_curve_v2():
    rows = {'unv': [], 'ver': []}
    for mode, verified in (('unv', False), ('ver', True)):
        for n in range(65):
            e = [Evidence(str(i), f'origin{i}', p) for i, p in enumerate([.02, .65, .7, .75, .8, .85])]; links = []
            for j in range(n):
                e.append(Evidence(f'c{j}', f'paraphrase{j}', .02)); links.append(Link('0', f'c{j}', .8, verified))
            s, b = all_scores(e, links); rows[mode].append((s['mean'], s['fixed_partition'], b.lower, b.upper))
    u, v = np.array(rows['unv']), np.array(rows['ver']); x = np.arange(65)
    print('n=64 lower (unverified links, conf 0.80):', round(u[-1, 2], 4), '| lower (verified links):', round(v[-1, 2], 4), '| upper:', round(u[-1, 3], 4), round(v[-1, 3], 4))
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.fill_between(x, u[:, 2], u[:, 3], color='#cfe3f1', label='Envelope (b=1), unverified links at 0.80')
    ax.plot(x, u[:, 3], color=C['envelope_b1'], lw=1.8, label='Envelope upper bound')
    ax.plot(x, u[:, 2], color=C['envelope_b1'], lw=1.2, ls='-', label='Envelope lower bound, unverified links')
    ax.plot(x, v[:, 2], color='#D55E00', lw=1.8, ls=':', label='Envelope lower bound, verified links')
    ax.plot(x, u[:, 1], color=C['fixed_partition'], lw=1.8, label='Fixed-partition mean')
    ax.plot(x, u[:, 0], color=C['mean'], lw=1.8, ls='--', label='Report mean')
    ax.set_xlabel('Extra restated copies of the 0.02 report'); ax.set_ylabel('Fused score or bound')
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.38)); fig.tight_layout(); save(fig, 'copy_sensitivity_v2')


if __name__ == '__main__':
    copy_curve_v2()


def sweep_fig():
    import pandas as pd
    rows = pd.DataFrame(json.load(open(ROOT / 'results/revision_sim_rows.json')))
    names = {'mean': 'Report mean', 'max': 'Maximum', 'fixed_partition': 'Fixed grouping', 'cautious_ss': 'Cautious SS', 'env_base': 'Envelope (b=1)'}
    col = {'mean': '#999999', 'max': '#CC79A7', 'fixed_partition': '#E69F00', 'cautious_ss': '#009E73', 'env_base': '#0072B2'}
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.5))
    spec = [('vc', 'allow_unsafe', 'Unsafe admission (%)', 'Variable copies, false-safe attacker\n(allow gate, operational)'),
            ('vf', 'allow_unsafe', 'Unsafe admission (%)', 'Variable copies plus forged links\n(allow gate, operational)'),
            ('vc_inflate', 'block_fpr', 'False-block rate on benign cases (%)', 'Score-inflating attacker\n(block gate, operational)')]
    for ax, (sc, metric, yl, title) in zip(axs, spec):
        for m in names:
            d = rows[(rows.scenario == sc) & (rows.method == m)].groupby('signal')[metric]
            mu, sd = d.mean() * 100, d.std() * 100
            ax.errorbar(mu.index, mu.values, yerr=sd.values, marker='o', ms=3.5, lw=1.4, capsize=1.5, color=col[m], label=names[m], elinewidth=.6)
        ax.set_xlabel('Class signal'); ax.set_ylabel(yl); ax.set_title(title, fontsize=8.8); ax.set_ylim(-3, 103); ax.set_xticks([.4, .8, 1.2, 1.7])
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=8, frameon=False, loc='lower center', ncol=5, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, 'signal_sweep')


if __name__ == '__main__':
    sweep_fig()
