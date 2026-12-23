#!/usr/bin/env python
"""Figure: where the DSIRP cost of each method comes from (travel, holding, shortage), 20 and 50 customers.

    python dsirp_cost_parts.py        # writes dsirp_cost_parts.pdf, .png and .csv next to this file

Learned methods: 2,000 training episodes, mean over 10 seeds, error bar = standard error over the seeds.
Rules: no training, one run.  30 test instances per size (drawn by flat_dqn/dsirp_gen.py, not the published ones).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'runs_long' / 'results'
RULES = HERE.parents[2] / 'ssco-intact-combination-8d0a2d' / 'experiments' / 'runs_baselines'
SEEDS = range(42, 52)
PARTS = [('travel', 'Travel', '#6a4ce2'), ('holding', 'Holding', '#f2a600'), ('shortage', 'Shortage', '#ee7fac')]
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
METHODS = [('INTACT-RL', lambda n: [RUNS / 'intact_rl_e2000' / f'dsirp_n{n}_s{s}' / 'episodes.csv' for s in SEEDS]),
           ('WS-option', lambda n: [RUNS / f'ws_routing_e2000_dsirp_n{n}/experiments/runs/ws_routing_{s}/dsirp/test.csv' for s in SEEDS]),
           ('Flat DQN', lambda n: [RUNS / 'flat_dqn_e2000_u4' / f'dsirp_n{n}_s{s}' / 'episodes.csv' for s in SEEDS]),
           None,                                          # gap between the learned methods and the rules
           ('Serve all', lambda n: [RULES / 'rules' / f'dsirp_n{n}' / 'all' / 'episodes.csv']),
           ('Safety stock', lambda n: [RULES / 'rules' / f'dsirp_n{n}' / 'need_sd' / 'episodes.csv']),
           ('Net gain', lambda n: [RULES / 'intact_controls' / f'dsirp_n{n}' / 'net1' / 'episodes.csv'])]


def load(path):
    with open(path, newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r['instance'])
    a = np.array([[float(r[k]) for k, _, _ in PARTS] for r in rows])
    assert len(rows) == 30 and np.allclose(a.sum(1), [float(r['cost']) for r in rows], rtol=1e-6), path
    return [r['instance'] for r in rows], a


plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8.5, 'axes.linewidth': .8, 'axes.edgecolor': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': INK, 'pdf.fonttype': 42, 'legend.frameon': False})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
table = []
for ax, n in zip(axes, (20, 50)):
    y, ticks, names, ids = 0.0, [], [], None
    for item in METHODS:
        if item is None:
            y += .45
            continue
        name, files = item
        runs = [load(f) for f in files(n)]
        ids = ids or runs[0][0]
        assert all(r[0] == ids for r in runs)
        seeds = np.array([r[1].mean(0) for r in runs]) / 1000                # [seed, part], thousands
        mean, total = seeds.mean(0), seeds.sum(1)
        sem = total.std(ddof=1) / len(total) ** .5 if len(total) > 1 else 0.0
        left = 0.0
        for (key, label, color), v in zip(PARTS, mean):
            ax.barh(y, v, left=left, height=.66, color=color, edgecolor='white', linewidth=.8, label=label if y == 0 else None, zorder=2)
            left += v
        if sem:
            ax.errorbar(left, y, xerr=sem, color=INK, lw=.8, capsize=1.8, capthick=.8, zorder=3)
        ax.text(left + sem + .012 * (24 if n == 20 else 37), y, f'{left:.1f}', va='center', ha='left', fontsize=8.5,
                fontweight='bold' if name == 'INTACT-RL' else 'normal')
        table.append(dict(customers=n, method=name, runs=len(runs), **{k: round(float(v) * 1000, 1) for (k, _, _), v in zip(PARTS, mean)},
                          cost=round(left * 1000, 1), sem=round(sem * 1000, 1)))
        ticks.append(y)
        names.append(name)
        y += 1
    ax.set_yticks(ticks, names)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', length=2.5, width=.6)
    ax.set_xlim(0, 24 if n == 20 else 37)
    ax.set_title(f'DSIRP, {n} customers', fontsize=9, loc='left', pad=6)
    ax.set_xlabel('Cost per episode (thousands)')
    ax.grid(axis='x', color=GRID, lw=.6)
    ax.set_axisbelow(True)
axes[0].invert_yaxis()
axes[0].get_yticklabels()[0].set_fontweight('bold')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.0), handlelength=1.1, handleheight=1.0, columnspacing=2.2)
fig.tight_layout(rect=(0, 0, 1, .925), w_pad=1.6)
fig.savefig(HERE / 'dsirp_cost_parts.pdf')
fig.savefig(HERE / 'dsirp_cost_parts.png', dpi=300)
with open(HERE / 'dsirp_cost_parts.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
for r in table:
    print(r)
