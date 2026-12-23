"""Print the sensitivity checks of config_check/ next to the main Kaggle run (read-only).

    python config_check_report.py runs_ws_paper/config_check runs_ws_paper/kaggle/*/results.zip
"""
import ast
import collections
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
check = Path(sys.argv[1])
files = {}
for zp in sys.argv[2:]:
    z = zipfile.ZipFile(zp)
    for n in z.namelist():
        files[n] = z


def zrows(name):
    with files[name].open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8')))


def crows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sd(xs):
    xs = list(xs)
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5


def line(label, per_seed, key='reward'):
    vals = {s: mean(float(r[key]) for r in rows) for s, rows in sorted(per_seed.items())}
    if not vals:
        return
    print(f'  {label:44s} {mean(vals.values()):7.2f} ± {sd(vals.values()):5.2f}  per seed: '
          + ' '.join(f'{s}:{v:.2f}' for s, v in vals.items()))


def schedules(per_seed):
    for s, rows in sorted(per_seed.items()):
        b = [ast.literal_eval(r['budgets']) for r in rows]
        top, cnt = collections.Counter(tuple(x) for x in b).most_common(1)[0]
        print(f'      seed {s}: mean/day {" ".join("%.1f" % mean(x[t] for x in b) for t in range(len(b[0])))}'
              f' | most common x{cnt} {list(top)}')


def main_run(prefix, policy, n):
    out = {}
    for name in files:
        m = re.fullmatch(prefix + r'_s(\d+)/' + re.escape(policy) + f'_n{n}\\.csv', name)
        if m:
            out[int(m.group(1))] = zrows(name)
    return out


def check_run(prefix, policy, n):
    out = {}
    for d in sorted(check.glob(prefix + '_s*')):
        f = d / f'{policy}_n{n}.csv'
        if f.exists():
            out[int(d.name.rsplit('_s', 1)[1])] = crows(f)
    return out


print('AIM n=200, T=10, K=20 (undiscounted mean over 100 test graphs; ± = sd across training seeds)')
for pol in ('WS-option', 'average-agent', 'static-agent'):
    line(f'main run, 10 episodes/epoch: {pol}', main_run('aim_ws_T10_K20', pol, 200))
    line(f'15 episodes/epoch (released Main.py): {pol}', check_run('chk_aim_it15_T10_K20', pol, 200))
line('main run, test epsilon 0: WS-option', main_run('aim_ws_T10_K20', 'WS-option', 200))
line('same models, test epsilon 0.1: WS-option', check_run('chk_aim_eps01_T10_K20', 'WS-option', 200))
line('main run, test epsilon 0: agent-score', main_run('aim_ws_T10_K20', 'agent-score', 200))
line('same models, test epsilon 0.1: agent-score', check_run('chk_aim_eps01_T10_K20', 'agent-score', 200))
print('    schedules with 15 episodes/epoch:')
schedules(check_run('chk_aim_it15_T10_K20', 'WS-option', 200))

for K in (20, 30):
    print(f'\nRPP n=100, T=10, K={K}')
    line('main run, 10 episodes/epoch (200 updates)', main_run(f'rpp_ws_T10_K{K}', 'WS-option', 100))
    line('100 episodes/epoch (2000 updates)', check_run(f'chk_rpp_it100_T10_K{K}', 'WS-option', 100))
    print('    schedules with 100 episodes/epoch:')
    schedules(check_run(f'chk_rpp_it100_T10_K{K}', 'WS-option', 100))

# How much does the choice of ONE test graph matter (the released script tests on a single graph)?
print('\nAIM n=200: on how many of the 100 test graphs does WS-option (mean of 5 seeds) beat every heuristic?')
for T, K in ((10, 10), (10, 20), (10, 30), (20, 10)):
    ws = collections.defaultdict(list)
    for s, rows in main_run(f'aim_ws_T{T}_K{K}', 'WS-option', 200).items():
        for r in rows:
            ws[r['graph_seed']].append(float(r['reward']))
    heur = collections.defaultdict(dict)
    for name in files:
        m = re.fullmatch(f'aim_base_n200_T{T}_K{K}/(.+)_n200\\.csv', name)
        if m:
            for r in zrows(name):
                heur[r['graph_seed']][m.group(1)] = float(r['reward'])
    wins = sum(mean(v) > max(heur[g].values()) for g, v in ws.items())
    spread = [max(h.values()) for h in heur.values()]
    one = {p: [heur[g][p] for g in heur] for p in next(iter(heur.values()))}
    print(f'  T={T}, K={K}: {wins}/100 graphs; best-heuristic value across graphs: min {min(spread):.0f}, '
          f'max {max(spread):.0f}, sd {sd(spread):.1f}; normal-score across graphs sd {sd(one["normal-score"]):.1f}')
