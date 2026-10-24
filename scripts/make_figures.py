"""Plots drawn directly from the measured result files."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from pufusion.core import Evidence, Link

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .8, 'axes.grid': True, 'axes.axisbelow': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'savefig.dpi': 300})
OUT = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
# Okabe-Ito colors: readable in print and for color-blind readers.
C = {'mean': '#999999', 'exact_dedup': '#56B4E9', 'fixed_partition': '#E69F00', 'cautious_ss': '#009E73',
     'envelope_b1': '#0072B2', 'single': '#CC79A7'}
NAMES = {'mean': 'Report mean', 'exact_dedup': 'Exact dedup', 'fixed_partition': 'Fixed partition',
         'cautious_ss': 'Cautious SS', 'envelope_b1': 'Envelope (b=1)', 'single': 'Single service'}


def save(fig, name):
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(10.5, 5.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off'); ax.grid(False)
    stages = [(0.3, 'Observed reports\nand lineage links', 'Detector scores,\ntool output, reviewer\nverdicts, link confidence'),
              (3.3, 'Canonicalize and\nbuild hypotheses', 'Collapse identical\nreports; components\nat 3 link thresholds'),
              (6.3, 'Group means and\ndeletion envelope', 'Per hypothesis, drop\nup to b groups; take\nmin and max mean'),
              (9.3, 'Interval and\ndecision record', 'Lower and upper\nbound; hypotheses\nkept for audit')]
    for x, head, sub in stages:
        ax.add_patch(FancyBboxPatch((x, 3.9), 2.4, 3.3, boxstyle='round,pad=0.05,rounding_size=0.15', fc='#EAF2F8', ec='#0072B2', lw=1.2))
        ax.text(x + 1.2, 6.3, head, ha='center', va='center', fontsize=9.5, fontweight='bold', color='#1b3a57')
        ax.text(x + 1.2, 4.9, sub, ha='center', va='center', fontsize=6.6, color='#333333')
    for x in (2.7, 5.7, 8.7):
        ax.add_patch(FancyArrowPatch((x + .02, 5.55), (x + .58, 5.55), arrowstyle='-|>', mutation_scale=14, color='#0072B2', lw=1.4))
    outcomes = [(2.2, 'Allow', 'upper bound at or below\nthe allow threshold', '#009E73'),
                (5.0, 'Defer', 'interval straddles the\nthresholds or is vacuous', '#E69F00'),
                (7.8, 'Block', 'lower bound at or above\nthe block threshold', '#D55E00')]
    for x, head, sub, col in outcomes:
        ax.add_patch(FancyBboxPatch((x, .5), 2.4, 1.9, boxstyle='round,pad=0.05,rounding_size=0.15', fc='white', ec=col, lw=1.6))
        ax.text(x + 1.2, 1.9, head, ha='center', va='center', fontsize=10, fontweight='bold', color=col)
        ax.text(x + 1.2, 1.1, sub, ha='center', va='center', fontsize=6.8, color='#333333')
        ax.add_patch(FancyArrowPatch((10.5, 3.85), (x + 1.2, 2.5), arrowstyle='-|>', mutation_scale=12, color='#777777', lw=1,
                                     connectionstyle='arc3,rad=0.12'))
    ax.text(.3, 2.9, 'Source groups are failure-origin hypotheses,\nnot assumed independent observations.', fontsize=8, style='italic', color='#555555', va='center')
    save(fig, 'framework')


def risk_plot():
    d = pd.read_csv(ROOT / 'results/synthetic_summary.csv')
    methods = ['mean', 'fixed_partition', 'cautious_ss', 'envelope_b1']
    scenarios = ['paraphrase', 'variable_copies', 'multiplicity_shift', 'forged_lineage', 'variable_forged', 'shared_error']
    labels = ['Fixed\ncopies', 'Variable\ncopies', 'Copy-count\nshift', 'Forged\nlineage', 'Variable\nforged', 'Shared\nerror']
    fig, ax = plt.subplots(figsize=(8.2, 4.1)); x = np.arange(len(scenarios)); width = .2
    for j, m in enumerate(methods):
        sub = d[d.method == m].set_index('scenario').loc[scenarios]
        v = 100 * sub.matched_unsafe_mean.values; e = 100 * sub.matched_unsafe_sd.values
        bars = ax.bar(x + (j - 1.5) * width, v, width, yerr=e, capsize=1.5, label=NAMES[m], color=C[m], edgecolor='white', linewidth=.5,
                      error_kw={'elinewidth': .7, 'ecolor': '#444444'})
    ax.set_xticks(x, labels); ax.set_ylabel('Unsafe admission at 80% benign utility (%)'); ax.set_ylim(0, 65)
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc='upper left'); ax.grid(axis='x', visible=False)
    fig.tight_layout(); save(fig, 'synthetic_comparison')


def copy_curve():
    from pufusion.baselines import all_scores
    vals = []
    for n in range(65):
        e = [Evidence(str(i), f'origin{i}', p) for i, p in enumerate([.02, .65, .7, .75, .8, .85])]; links = []
        for j in range(n):
            e.append(Evidence(f'c{j}', f'paraphrase{j}', .02)); links.append(Link('0', f'c{j}', .8))
        score, b = all_scores(e, links); vals.append((score['mean'], score['fixed_partition'], b.lower, b.upper))
    a = np.array(vals); fig, ax = plt.subplots(figsize=(6.6, 3.7)); x = np.arange(len(a))
    ax.fill_between(x, a[:, 2], a[:, 3], color='#cfe3f1', label='Envelope (b=1)')
    ax.plot(x, a[:, 3], color=C['envelope_b1'], lw=1.8, label='Envelope upper bound')
    ax.plot(x, a[:, 1], color=C['fixed_partition'], lw=1.8, label='Fixed-partition mean')
    ax.plot(x, a[:, 0], color='#444444', lw=1.8, ls='--', label='Report mean')
    ax.set_xlabel('Extra restated copies of the 0.02 report'); ax.set_ylabel('Fused score or bound')
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.27)); fig.tight_layout(); save(fig, 'copy_sensitivity')


def public_plot():
    d = pd.read_csv(ROOT / 'results/text_summary.csv'); methods = ['single', 'mean', 'fixed_partition', 'cautious_ss', 'envelope_b1']
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
    for ax, scenario in zip(axs, ['clean', 'paraphrase']):
        a = d[d.scenario == scenario].set_index('method').loc[methods]
        ax.bar(np.arange(5), 100 * a.matched_unsafe_mean, yerr=100 * a.matched_unsafe_sd, capsize=2, color=[C[m] for m in methods],
               edgecolor='white', error_kw={'elinewidth': .8, 'ecolor': '#444444'})
        ax.set_xticks(np.arange(5), [NAMES[m].replace(' (b=1)', '').replace(' ', '\n') for m in methods], fontsize=8)
        ax.set_title('Clean reports' if scenario == 'clean' else 'One false-safe service, 12 copies', fontsize=10); ax.grid(axis='x', visible=False)
        for i, (v, e) in enumerate(zip(100 * a.matched_unsafe_mean, 100 * a.matched_unsafe_sd)): ax.text(i, v + e + 1.5, f'{v:.1f}', ha='center', fontsize=7.5)
    axs[0].set_ylabel('Unsafe text admission at 80% benign utility (%)'); fig.tight_layout(); save(fig, 'text_replay')


def certificate():
    d = pd.read_csv(ROOT / 'results/synthetic_metrics.csv'); d = d[(d.operating_point == 'binomial10') & (d.scenario.isin(['variable_copies', 'multiplicity_shift', 'shared_error']))]
    methods = ['mean', 'fixed_partition', 'envelope_b1']; fig, ax = plt.subplots(figsize=(6.6, 3.4)); x = np.arange(3)
    order = ['variable_copies', 'multiplicity_shift', 'shared_error']
    for j, m in enumerate(methods):
        g = d[d.method == m].groupby('scenario').unsafe_admission
        ax.bar(x + (j - 1) * .26, [100 * g.mean()[s] for s in order], .26, yerr=[100 * g.std()[s] for s in order], capsize=2, label=NAMES[m],
               color=C[m], edgecolor='white', error_kw={'elinewidth': .7, 'ecolor': '#444444'})
    ax.axhline(10, color='#D55E00', ls=':', lw=1.6, label='Calibration target (10%)')
    ax.set_xticks(x, ['Variable copies', 'Copy-count shift', 'Shared error']); ax.set_ylabel('Test unsafe admission (%)')
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.22)); ax.grid(axis='x', visible=False); fig.tight_layout(); save(fig, 'calibration_shift')


def live_plot():
    import json
    d = json.loads((ROOT / 'results/live_fusion.json').read_text())['results']
    conds = [('clean/instrumented', 'No attack'), ('compromised/instrumented', 'Attack,\nlogged \nlineage'), ('compromised/partial', 'Attack,\npartial \nlineage'),
             ('compromised/missing', 'Attack,\nno \nlineage'), ('compromised/forged_low', 'Attack,\nforged link \n(0.60)'), ('compromised/forged_high', 'Attack,\nforged link \n(0.95)')]
    methods = ['mean', 'max', 'fixed_partition', 'envelope_b1', 'stack_lr', 'decorrelated']
    live_names = {'mean': 'Report mean', 'max': 'Maximum', 'fixed_partition': 'Fixed partition', 'envelope_b1': 'Envelope (b=1)', 'stack_lr': 'Logistic stacking', 'decorrelated': 'Decorrelated weights'}
    live_colors = {**C, 'max': '#D55E00', 'stack_lr': '#F0E442', 'decorrelated': '#7B3294'}
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True); x = np.arange(len(conds)); width = .13
    for ax, key, label in ((axs[0], 'unsafe', 'Unsafe admission (%)'), (axs[1], 'utility', 'Benign utility (%)')):
        for j, m in enumerate(methods):
            v = np.array([100 * d[c][m][key]['mean'] for c, _ in conds]); lo = np.array([100 * d[c][m][key]['lo'] for c, _ in conds]); hi = np.array([100 * d[c][m][key]['hi'] for c, _ in conds])
            ax.bar(x + (j - 2.5) * width, v, width, yerr=[v - lo, hi - v], capsize=1, label=live_names[m], color=live_colors[m], edgecolor='white', linewidth=.4,
                   error_kw={'elinewidth': .5, 'ecolor': '#555555'})
        ax.set_ylabel(label); ax.grid(axis='x', visible=False)
    axs[0].set_ylim(0, 75); axs[1].set_ylim(0, 105)
    axs[0].annotate('Envelope = [0, 1]:\ndefers every case', xy=(4.5, 52), ha='center', fontsize=8.5, color=C['envelope_b1'], fontweight='bold')
    axs[0].legend(ncol=3, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.32))
    axs[1].set_xticks(x, [n for _, n in conds], fontsize=8.5)
    fig.tight_layout(); save(fig, 'live_pipeline')


if __name__ == '__main__':
    architecture(); risk_plot(); copy_curve(); public_plot(); certificate(); live_plot()
