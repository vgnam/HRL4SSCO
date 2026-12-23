#!/usr/bin/env python
"""Figure: how many nodes each method spends per day (2,000 training episodes, 10 seeds, 100 test instances).

    python budget_by_day.py            # writes budget_by_day.pdf, .png and .csv next to this file

Thin lines are single training seeds (mean over the test instances), thick lines the mean over seeds.
Data: experiments/runs_long/results.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'runs_long' / 'results'
SEEDS = range(42, 52)
PANELS = [dict(title='SOP  (N = 200, T = 10, K = 30)', T=10, K=30, name='rpp200_T10_K30', ws='rpp200_ws_T10_K30', n=200, step=1),
          dict(title='AIM  (N = 500, T = 20, K = 25)', T=20, K=25, name='aim500_T20_K25', ws='aim500_ws_T20_K25', n=500, step=2)]
STYLE = {'INTACT-RL': dict(color='#257de0', marker='o', ls='-', z=5),
         'WS-option': dict(color='#f47230', marker='s', ls=(0, (4, 1.6)), z=4),
         'Flat DQN': dict(color='#00b894', marker='^', ls=(0, (1.4, 1.2)), z=3)}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def episodes(method, p, seed):
    if method == 'INTACT-RL':
        return RUNS / 'intact_rl_e2000' / f'{p["name"]}_s{seed}' / 'episodes.csv'
    if method == 'Flat DQN':
        return RUNS / 'flat_dqn_e2000_u4' / f'{p["name"]}_s{seed}' / 'episodes.csv'
    return RUNS / 'ws_paper_e2000' / f'{p["ws"]}_s{seed}' / f'WS-option_n{p["n"]}.csv'


def per_seed(method, p):
    """Nodes per day, [seed, day], averaged over the test instances of each seed."""
    out = []
    for s in SEEDS:
        with open(episodes(method, p, s), newline='') as f:
            days = [json.loads(r['budgets']) for r in csv.DictReader(f)]
        assert len(days) == 100 and all(len(d) <= p['T'] and sum(d) <= p['K'] for d in days), (method, p['name'], s)
        out.append(np.mean([d + [0] * (p['T'] - len(d)) for d in days], axis=0))
    return np.array(out)


plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8.5, 'axes.linewidth': .8, 'axes.edgecolor': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'pdf.fonttype': 42, 'legend.frameon': False})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
table = []
for ax, p in zip(axes, PANELS):
    day = np.arange(1, p['T'] + 1)
    for method, st in STYLE.items():
        y = per_seed(method, p)
        mean = y.mean(0)
        for row in y:
            ax.plot(day, row, color=st['color'], lw=.6, alpha=.35, zorder=st['z'] - 2.5, solid_capstyle='round')
        ax.plot(day, mean, color=st['color'], ls=st['ls'], lw=1.3, marker=st['marker'], ms=4, mec='white', mew=.6, zorder=st['z'], label=method, clip_on=False)
        table += [dict(panel=p['name'], method=method, day=int(d), mean=round(float(m), 3), min_seed=round(float(a), 3), max_seed=round(float(b), 3))
                  for d, m, a, b in zip(day, mean, y.min(0), y.max(0))]
        top = y.max(1) / y.sum(1)
        print(f'{p["name"]:16s}{method:10s} mean by day {np.round(mean, 1).tolist()}\n{"":26s} seeds with >= 90% on one day {int((top >= .9).sum())}/10,'
              f' that day {sorted((y.argmax(1) + 1)[top >= .9].tolist())}, busiest-day share {top.min():.2f} to {top.max():.2f}, mean spent {y.sum(1).mean():.2f}')
    ax.set_title(p['title'], fontsize=9, loc='left', color=INK, pad=6)
    ax.set_xlabel('Day')
    ax.set_xlim(.6, p['T'] + .4)
    ax.set_ylim(0, p['K'] * 1.04)
    ax.xaxis.set_major_locator(MultipleLocator(p['step']) if p['step'] == 1 else matplotlib.ticker.FixedLocator([1, 5, 10, 15, 20]))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis='y', color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=.6)
axes[0].set_ylabel('Nodes selected per day')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.0), handlelength=2.8, columnspacing=2.2)
fig.tight_layout(rect=(0, 0, 1, .92), w_pad=2.0)
fig.savefig(HERE / 'budget_by_day.pdf')
fig.savefig(HERE / 'budget_by_day.png', dpi=300)
with open(HERE / 'budget_by_day.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
