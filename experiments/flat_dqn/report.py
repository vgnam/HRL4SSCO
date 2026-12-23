#!/usr/bin/env python
"""One report for the four main benchmarks (AIM, RPP, DSIRP, DDWP) from every result folder.

    python -I report.py --unpack          # unpack experiments/runs_baselines/kaggle/*/results.zip first
    python -I report.py --out experiments/runs_baselines/REPORT.md

Result roots, all with the layout that batch.py writes: experiments/runs_baselines and every folder of
experiments/runs_baselines/kaggle_unpacked.  Also read: the WS-option runs of seeds 42-46 on AIM and RPP
(experiments/runs_ws_paper/kaggle/*/results.zip, which also hold the heuristics, greedy and GA), the
100-episodes-per-epoch RPP runs of the configuration check, and the WS-option seed-42 runs on DSIRP and
DDWP in the main checkout.

INTACT runs are read from <root>/intact, and the non-learned rules of experiments/intact/controls.py from
experiments/runs_baselines/intact_controls.

A cell of a trained policy is "mean over training seeds +- sd across seeds (number of seeds)" of the
per-seed mean over the test set.  "vs best" is the paired difference on the same test instances between
the seed-averaged policy and the best non-learned baseline, +- its standard error over instances.
Only csv and json files are read; no checkpoint is loaded.
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(WORKTREE / 'experiments' / 'ws_paper')]
import summarize as S  # noqa: E402
from batch import N_LARGE, N_MID, N_TEST_LARGE, SETTINGS, TK_LARGE, main_checkout  # noqa: E402

TK, GEN_N = S.TK, S.GEN_N
RUNS = WORKTREE / 'experiments' / 'runs_baselines'
RULES = dict(dsirp=['need', 'need_sd', 'all', 'none'], ddwp=['all', 'uniform', 'none'])


def unpack():
    for z in sorted((RUNS / 'kaggle').glob('*/results.zip')):
        target = RUNS / 'kaggle_unpacked' / z.parent.name
        if target.exists():
            continue
        with zipfile.ZipFile(z) as archive:
            names = archive.namelist()
            bad = [n for n in names if n.startswith(('/', '\\')) or ':' in n or '..' in Path(n).parts]
            if bad:
                raise SystemExit(f'{z}: refusing member names {bad[:3]}')
            target.mkdir(parents=True)
            archive.extractall(target)
        print(f'unpacked {z.parent.name}: {len(names)} files')


def rows_of(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def put(data, key, seed, value, origin, notes):
    if seed in data[key]:
        notes.append(f'{key} seed {seed}: a second run in {origin} is not used')
    else:
        data[key][seed] = value


def load_flat(roots, data, routing, notes, devices):
    for root in roots:
        for rj in sorted((root / 'flat_dqn').glob('*/result.json')):
            r = json.loads(rj.read_text())
            if not (rj.parent / 'episodes.csv').exists():
                continue
            rows, cfg, seed = rows_of(rj.parent / 'episodes.csv'), r['config'], r['seed']
            devices[r.get('device', 'cpu')] += 1
            if r['problem'] in ('aim', 'rpp'):
                variant = 'aim-gen' if r['problem'] == 'aim' and cfg.get('n_train') else r['problem']
                if r['problem'] == 'rpp' and cfg.get('n') not in (None, 100):   # as in summarize.load
                    variant = f"rpp-n{cfg['n']}"
                for n in sorted({int(x['n']) for x in rows}):
                    part = [x for x in rows if int(x['n']) == n]
                    value = (np.array([float(x['score']) for x in part]), np.array([float(x['discounted']) for x in part]))
                    put(data, (variant, cfg['T'], cfg['K'], n, 'flat-DQN'), seed, value, root.name, notes)
            elif r['problem'] in SETTINGS:
                setting = cfg.get('config') or SETTINGS[r['problem']][0]
                put(routing, (r['problem'], setting, 'flat-DQN'), seed, costs(r['problem'], rows), root.name, notes)


REFS = ('INTACT base rule', 'Prophet teacher')            # what INTACT continues with in its rollouts; its online teacher


def load_intact(roots, data, routing, notes, extra):
    """Runs of experiments/intact/main.py.  extra[label] collects the result files of one table cell."""
    files = (('episodes', 'INTACT'), ('base_episodes', REFS[0]), ('teacher_episodes', REFS[1]))
    for root in roots:
        for rj in sorted((root / 'intact').glob('*/result.json')):
            r = json.loads(rj.read_text())
            cfg, seed, problem = r['config'], r['seed'], r['problem']
            if not (rj.parent / 'episodes.csv').exists():
                continue
            for name, method in files:
                f = rj.parent / f'{name}.csv'
                if not f.exists():
                    continue
                rows = rows_of(f)
                if problem in ('aim', 'rpp'):
                    n = int(cfg['n'])
                    variant = problem if problem == 'aim' or n == 100 else f'rpp-n{n}'
                    label = (problem, n, cfg['T'], cfg['K'])
                    value = (np.array([float(x['score']) for x in rows]), np.array([float(x['discounted']) for x in rows]))
                    put(data, (variant, cfg['T'], cfg['K'], n, method), seed, value, root.name, notes)
                else:
                    label = (problem, cfg.get('config') or SETTINGS[problem][0])
                    put(routing, label + (method,), seed, costs(problem, rows), root.name, notes)
            if not any(x['seed'] == seed for x in extra[label]):
                extra[label].append(r)


def intact_section(extra, rep, rr):
    """What only the INTACT runs record: the parts of the method, RQ1 of the design note, and time."""
    if not extra:
        return []
    rows, rq = [], []
    for label in sorted(extra, key=lambda k: (('aim', 'rpp', 'dsirp', 'ddwp').index(k[0]), str(k[1:]))):
        runs = extra[label]
        name = f'{label[0].upper()} n={label[1]}, T={label[2]}, K={label[3]}' if len(label) == 4 else f'{label[0].upper()} {label[1]}'
        bases = defaultdict(int)
        for r in runs:
            bases['-'.join(r['base']) if isinstance(r['base'], list) else str(r['base'])] += 1
        last = [r['train']['iterations'][-1] for r in runs]
        mean = lambda v: float(np.nanmean(v)) if len(v) else float('nan')
        ctr = [x.get('contrast') for r in runs for x in r['train']['iterations']]
        ctr = [float('nan') if c is None else float(c) for c in ctr]
        found = [c for c in ctr if np.isfinite(c)]
        rows.append([name, len(runs), ', '.join(f'{b} ({c})' for b, c in sorted(bases.items())),
                     f"{mean([x['intents_met_by_decoder'] for x in last]):.0%}", f"{mean([r['intents_met'] for r in runs]):.0%}",
                     f'{len(found) / len(ctr):.0%}' if ctr else '—', f'{np.mean(found):.2f}' if found else '—',
                     f"{mean([r['train']['states'] for r in runs]):,.0f}", f"{mean([r['train_seconds'] for r in runs]) / 60:.1f}",
                     f"{mean([r['seconds_per_test_episode'] for r in runs]) * 1000:,.0f}",
                     f"{mean([r['teacher']['seconds_per_episode'] for r in runs if 'teacher' in r]) * 1000:,.0f}"])
        q = [r['train']['rq1'] for r in runs if r['train']['rq1'].get('states')]
        if q:
            a, ar, e, er = (mean([x[k] for x in q]) for k in ('action', 'action_rand', 'effect', 'effect_rand'))
            rq.append([name, f'{a:.3f}', f'{ar:.3f}', f'{a / ar:.2f}' if ar else '—', f'{e:.3f}', f'{er:.3f}',
                       f'{e / er:.2f}' if er else '—',
                       'effects' if er and ar and e / er < a / ar - 0.02 else 'actions' if er and ar and a / ar < e / er - 0.02 else 'neither'])
    parts = ['## INTACT: the parts', '',
             'INTACT (`experiments/intact`) is trained on 200 episodes of the real environment, like the other learned '
             'methods, but every state of those episodes additionally costs 8 hindsight solutions and up to 8 x 8 simulated '
             'continuations in a simulator of the problem; WS-option and the flat DQN use no simulator.  At test time it '
             'samples no futures.  "INTACT base rule" is the fixed rule its simulated continuations follow, played alone on '
             'the test set; "Prophet teacher" is the teacher played online on the test set (it samples 16 futures per '
             'decision, so it is a reference and not a deployable policy at the same cost).', '',
             '"decoder meets" is the share of the candidate intents of the teacher that the trained decoder realises within the '
             'tolerance, on the states of the last training round; "met at test" is the share of test decisions where the '
             'executed action meets the intent the planner proposed.  "conflicting pairs" is the share of training rounds '
             '(3 per run) in which the teacher produced at least one pair of candidate intents of the same size class that '
             'are far apart; without such a pair the contrastive loss of the decoder is not used in that round.  "contrast '
             'loss" is its mean where it was used; 0.00 means the margin was already satisfied, so it gave no gradient.', '',
             table(['setting', 'seeds', 'base rule chosen (seeds)', 'decoder meets', 'met at test', 'conflicting pairs',
                    'contrast loss', 'training states',
                    'training minutes', 'ms per test episode', 'teacher: ms per test episode'], rows), '']
    if rq:
        parts += ['### Do sampled futures agree more on effects than on actions?', '',
                  'At every training state the hindsight solutions of 8 sampled futures give 8 first decisions.  "actions" is '
                  'their mean pairwise Jaccard distance, "effects" the mean pairwise distance of their effect vectors (in '
                  'units of the effect scale); "random" is the same for random feasible actions of the same sizes.  A ratio '
                  'below 1 means the futures agree more than chance.  The last column names the space with the clearly '
                  'smaller ratio (by more than 0.02).', '',
                  table(['setting', 'actions', 'random', 'ratio', 'effects', 'random', 'ratio', 'futures agree more on'], rq), '']
    return parts


def load_controls():
    """Rules of experiments/intact/controls.py (run on this machine): {cell: {rule: rows}}."""
    out = {}
    for f in sorted((RUNS / 'intact_controls').glob('*/*/episodes.csv')):
        out.setdefault(f.parent.parent.name, {})[f.parent.name] = rows_of(f)
    return out


def control_section(rep, rr, routing, extra, graph_cells, controls):
    """INTACT against the planned methods and against non-learned rules on the hand-made effect features."""
    rows, count = [], defaultdict(int)

    def side(d, higher):
        se = d.std(ddof=1) / np.sqrt(len(d))
        if abs(d.mean()) <= 2 * se:
            return 'neither'
        return 'INTACT' if (d.mean() > 0) == higher else 'other'

    def line(name, planned_name, planned, ctrl_name, ctrl, intact, per_seed, higher, digits):
        n = min(len(ctrl), len(intact), len(planned))
        fmt = lambda v: f'{v:,.{digits}f}'
        pm = lambda d: f'{d.mean():+,.{digits}f} ± {d.std(ddof=1) / np.sqrt(len(d)):,.{digits}f}'
        d1, d2 = intact[:n] - planned[:n], intact[:n] - ctrl[:n]
        better = sum((v > ctrl[:n].mean()) if higher else (v < ctrl[:n].mean()) for v in per_seed)
        a1, a2 = side(d1, higher), side(d2, higher)
        count['cells'] += 1
        count['planned ' + a1] += 1
        count['rule ' + a2] += 1
        rows.append([name, fmt(intact[:n].mean()), f'{planned_name}: {fmt(planned[:n].mean())}', pm(d1),
                     a1.replace('other', 'the planned method'), f'{ctrl_name}: {fmt(ctrl[:n].mean())}', pm(d2),
                     f'{better}/{len(per_seed)}', a2.replace('other', 'the rule')])

    for label, col, cell, others, ekey in graph_cells:
        runs = rep.d.get(col.get('INTACT'))
        best = rep.best([col[p] for p in others if p in col])
        if not runs or not best:
            continue
        if cell is not None:
            cands = {f'effect-greedy, {rule}': np.array([float(x['score']) for x in r]) for rule, r in controls.get(cell, {}).items()}
        else:
            bases = {str(r['base']) for r in extra.get(ekey, [])}
            cands = ({f'{b} (the base rule)': rep.avg(col[REFS[0]]) for b in bases}
                     if len(bases) == 1 and col.get(REFS[0]) in rep.d else {})
        if not cands:
            continue
        name = max(cands, key=lambda k: cands[k].mean())
        line(label, best[4], rep.avg(best), name, cands[name], rep.avg(col['INTACT']),
             [float(a[rep.m].mean()) for a in runs.values()], True, 2)
    for problem in ('dsirp', 'ddwp'):
        for setting in SETTINGS[problem]:
            ra = routing.get((problem, setting, 'INTACT'))
            ctrl = {rule: costs(problem, r) for rule, r in controls.get(f'{problem}_{setting}', {}).items()}
            have = [(np.mean(list(rr.per_seed((problem, setting, m)).values())), m)
                    for m in RULES[problem] + ['WS-option', 'flat-DQN'] if routing.get((problem, setting, m))]
            if not ra or not ctrl or not have:
                continue
            best = routing[(problem, setting, min(have)[1])]
            order = [k for k in rr.order(problem, setting)
                     if all(k in c for c in ra.values()) and all(k in c for c in ctrl.values()) and all(k in c for c in best.values())]
            mean = lambda runs: np.mean([[c[k] for k in order] for c in runs.values()], axis=0)
            name = min(ctrl, key=lambda k: np.mean([ctrl[k][i] for i in order]))
            line(f'{problem.upper()} {setting}', min(have)[1], mean(best), name, np.array([ctrl[name][k] for k in order]),
                 mean(ra), [float(np.mean([c[k] for k in order])) for c in ra.values()], False, 0)
    if not rows:
        return []
    c = count
    return ['### Is it what was learned, or the hand-made effect features?', '',
            '"best planned method" is the best of the published heuristics, WS-option and the flat DQN (the mean over its '
            'training seeds where it is a learned one).', '',
            'The networks of INTACT receive, for every element, a hand-made marginal effect.  The rules in the second '
            'comparison use those numbers and nothing else: no futures, no teacher, no network '
            '(`experiments/intact/controls.py`; on RPP the rule of this kind is `paced`, the base rule of the adapter).  They '
            'were written after the INTACT results were in, and where several variants exist the best one **on the test '
            'set** is shown, which favours the rule.', '',
            'Both differences are paired over the test instances, with INTACT and a learned method averaged over their '
            'training seeds, ± the standard error over instances; "ahead" names the side that leads by more than two '
            'standard errors.', '',
            f'Against the best planned method INTACT is ahead in {c["planned INTACT"]} of {c["cells"]} cells and behind in '
            f'{c["planned other"]}.  Against the rule on its own effect features it is ahead in {c["rule INTACT"]} and behind '
            f'in {c["rule other"]}.', '',
            table(['setting', 'INTACT', 'best planned method', 'INTACT - planned', 'ahead', 'best rule on the effect features',
                   'INTACT - rule', 'INTACT seeds better than the rule', 'ahead'], rows), '',
            'AIM: nodes greedy by the expected spread after two days, under a fixed budget schedule.  DSIRP `net1`: serve the '
            'set with the best (expected shortage penalty avoided this period) - (holding) - (tour length).  DDWP '
            '`due-next`: also dispatch what becomes mandatory at the next wave; its three effect coordinates have no '
            'common unit, so this rule uses one of them only and a better rule on these features may exist.', '']


def costs(problem, rows):
    key = (lambda x: (x['instance'], x['seed'])) if problem == 'ddwp' else (lambda x: x['instance'])
    return {key(x): float(x['cost']) for x in rows}


def load_routing(roots, routing, notes):
    for problem, settings in SETTINGS.items():
        user = main_checkout() / 'experiments' / 'runs' / 'ws_routing_42' / problem / 'test.csv'
        if user.exists():
            put(routing, (problem, settings[0], 'WS-option'), 42, costs(problem, rows_of(user)), 'main checkout', notes)
        for root in roots:
            for setting in settings:
                name = problem if setting == settings[0] else f'{problem}_{setting}'
                for rule in RULES[problem]:
                    f = root / 'rules' / name / rule / 'episodes.csv'
                    if f.exists() and None not in routing[(problem, setting, rule)]:
                        routing[(problem, setting, rule)][None] = costs(problem, rows_of(f))
                folder = root / ('ws_routing' if setting == settings[0] else f'ws_routing_{setting}') / 'experiments' / 'runs'
                for f in sorted(folder.glob(f'ws_routing_*/{problem}/test.csv')):
                    seed = int(re.search(r'ws_routing_(\d+)', f.as_posix()).group(1))
                    put(routing, (problem, setting, 'WS-option'), seed, costs(problem, rows_of(f)), root.name, notes)


class Routing:
    def __init__(self, data):
        self.d = data

    def order(self, problem, setting):
        return sorted(self.d[(problem, setting, RULES[problem][0])][None])

    def per_seed(self, key):
        return {s: float(np.mean(list(c.values()))) for s, c in self.d.get(key, {}).items()}

    def cell(self, key):
        means = list(self.per_seed(key).values())
        if not means:
            return '—'
        if list(self.d[key]) == [None]:
            return f'{means[0]:,.0f}'
        sd = np.std(means, ddof=1) if len(means) > 1 else float('nan')
        return f'{np.mean(means):,.0f} ± {sd:,.0f} ({len(means)})'

    def best_rule(self, problem, setting):
        have = [(self.per_seed((problem, setting, r))[None], r) for r in RULES[problem] if self.d.get((problem, setting, r))]
        return min(have)[1] if have else None

    def paired(self, key, problem, setting):
        rule = self.best_rule(problem, setting)
        runs = self.d.get(key)
        if not runs or rule is None:
            return '—', '—'
        base = self.d[(problem, setting, rule)][None]
        order = [k for k in self.order(problem, setting) if all(k in c for c in runs.values())]
        mean = np.mean([[c[k] for k in order] for c in runs.values()], axis=0)
        d = mean - np.array([base[k] for k in order])
        better = sum(np.mean([c[k] for k in order]) < np.mean([base[k] for k in order]) for c in runs.values())
        return f'{d.mean():+,.0f} ± {d.std(ddof=1) / np.sqrt(len(d)):,.0f}', f'{better}/{len(runs)}'


def paper_jobs(paths):
    """(job, results, reader of a csv next to result.json) for every ws_paper job in folders and zips."""
    for p in map(Path, paths):
        if p.is_file():
            with zipfile.ZipFile(p) as z:
                for name in sorted(n for n in z.namelist() if n.endswith('result.json')):
                    d = json.loads(z.read(name))
                    folder = name[:-len('result.json')]
                    yield d['job'], d['results'], lambda f, z=z, folder=folder: list(
                        csv.DictReader(io.StringIO(z.read(folder + f).decode('utf-8'))))
        else:
            for rj in sorted(p.rglob('result.json')):
                d = json.loads(rj.read_text())
                yield d['job'], d['results'], lambda f, rj=rj: rows_of(rj.parent / f)


def schedules(paper, long_runs, roots):
    """-> out[(problem, n, T, K)][method] = one mean budget vector per training seed (trained and tested on n)."""
    out = defaultdict(lambda: defaultdict(list))

    def add(key, method, rows):
        plans = [json.loads(x['budgets']) for x in rows]
        if plans and len({len(b) for b in plans}) == 1:
            out[key][method].append(np.mean(plans, axis=0))

    for paths, method in ((paper, 'WS-option'), (long_runs, 'WS-option 20x100')):
        for job, results, read in paper_jobs(paths):
            n = job.get('n_train')
            plain = isinstance(n, int) and (job['kind'] == 'rpp_ws' or (job['kind'] == 'aim_ws' and job['sleep'] == [1, 2]))
            if plain and any(r['policy'] == 'WS-option' and r['n_nodes'] == n for r in results):
                add((job['kind'][:3], n, job['T'], job['K']), method, read(f'WS-option_n{n}.csv'))
    for root in roots:
        for rj in sorted((root / 'flat_dqn').glob('*/result.json')):
            r = json.loads(rj.read_text())
            cfg = r['config']
            if r['problem'] in ('aim', 'rpp') and not cfg.get('n_train') and (rj.parent / 'episodes.csv').exists():
                n = cfg.get('n') or (100 if r['problem'] == 'rpp' else 200)
                add((r['problem'], n, cfg['T'], cfg['K']), 'flat-DQN', [x for x in rows_of(rj.parent / 'episodes.csv') if int(x['n']) == n])
    return out


def schedule_section(out):
    parts = ['## Budget schedules on AIM and RPP', '',
             'Mean budget spent per day on the test set, averaged over training seeds.  "first" and "last" are the '
             'shares of the spent budget that go to the first and the last day; "one-day seeds" counts the training '
             'seeds that put at least 90% of it on a single day.', '']
    rows = []
    for (problem, n, T, K) in sorted(out):
        for method in ('WS-option', 'WS-option 20x100', 'flat-DQN'):
            runs = out[(problem, n, T, K)].get(method)
            if not runs:
                continue
            mean = np.mean(runs, axis=0)
            total = max(mean.sum(), 1e-9)
            single = sum(v.max() >= 0.9 * max(v.sum(), 1e-9) for v in runs)
            rows.append([problem.upper(), f'n={n}, T={T}, K={K}', method, len(runs), f'{mean.sum():.1f}', f'{mean[0] / total:.0%}',
                         f'{mean[-1] / total:.0%}', f'{single}/{len(runs)}', ' '.join(f'{v:.1f}' for v in mean)])
    return parts + [table(['problem', 'setting', 'method', 'seeds', 'spent', 'first', 'last', 'one-day seeds', 'mean budget per day'], rows), '']


def routing_detail(roots, problem, columns):
    """Mean of some columns of the per-episode files, by setting and method (seeds pooled)."""
    settings = SETTINGS[problem]
    pool = defaultdict(list)
    for setting in settings:
        name = problem if setting == settings[0] else f'{problem}_{setting}'
        files = []
        user = main_checkout() / 'experiments' / 'runs' / 'ws_routing_42' / problem / 'test.csv'
        if setting == settings[0] and user.exists():
            files.append(('WS-option', user))
        for root in roots:
            files += [(rule, root / 'rules' / name / rule / 'episodes.csv') for rule in RULES[problem]]
            folder = root / ('ws_routing' if setting == settings[0] else f'ws_routing_{setting}') / 'experiments' / 'runs'
            files += [('WS-option', f) for f in sorted(folder.glob(f'ws_routing_*/{problem}/test.csv'))]
            files += [('flat-DQN', f) for f in sorted((root / 'flat_dqn').glob(f'{name}_s[0-9]*/episodes.csv'))]
            for stem, method in (('episodes', 'INTACT'), ('teacher_episodes', REFS[1])):
                files += [(method, f) for f in sorted((root / 'intact').glob(f'{problem}_{setting}_s[0-9]*/{stem}.csv'))]
        for method, f in files:
            if f.exists():
                rows = rows_of(f)
                pool[(setting, method)].append([np.mean([float(x[c]) for x in rows]) for c in columns])
    rows = []
    for method in RULES[problem] + ['WS-option', 'flat-DQN', 'INTACT', REFS[1]]:
        if not any((setting, method) in pool for setting in settings):
            continue
        cells = []
        for setting in settings:
            runs = pool.get((setting, method))
            cells.append(' / '.join(f'{v:,.0f}' for v in np.mean(runs, axis=0)) if runs else '—')
        rows.append([method] + cells)
    return table(['method'] + list(settings), rows)


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def graph_section(title, rep, columns, labels, learned, baselines, note='', refs=()):
    """columns: list of dicts policy -> key; baselines: policy names that are not learned."""
    rows, best = [], []
    for col in columns:
        best.append(rep.best([col[p] for p in baselines if p in col]))
    rows.append(['best non-learned baseline'] + [f'{b[4]}: {rep.cell(b)}' if b else '—' for b in best])
    for p in baselines:
        if any(p in col for col in columns):
            rows.append([p] + [rep.cell(col[p]) if p in col else '—' for col in columns])
    for p in learned:
        if p != 'INTACT' or any(col.get(p) in rep.d for col in columns):
            rows.append([p] + [rep.cell(col[p]) if p in col else '—' for col in columns])
    for p in refs:
        if any(col.get(p) in rep.d for col in columns):
            rows.append([p] + [rep.cell(col[p]) if col.get(p) in rep.d else '—' for col in columns])
    learned = [p for p in learned if p != 'INTACT' or any(col.get(p) in rep.d for col in columns)]
    for p in learned:
        rows.append([f'{p} vs best'] + [rep.paired(col[p], b) if b and col.get(p) in rep.d else '—' for col, b in zip(columns, best)])
    for p in learned:
        cells = []
        for col, b in zip(columns, best):
            runs = rep.d.get(col.get(p))
            if not runs or not b:
                cells.append('—')
                continue
            bar = rep.avg(b).mean()
            cells.append(f'{sum(float(a[rep.m].mean()) > bar for a in runs.values())}/{len(runs)}')
        rows.append([f'{p}: seeds above the best baseline'] + cells)
    if 'INTACT' in learned and refs:                      # what the learned part adds to the rule its rollouts follow
        a, b = 'INTACT', refs[0]
        rows.append([f'{a} vs its base rule'] + [rep.paired(col[a], col[b]) if col.get(a) in rep.d and col.get(b) in rep.d
                                                 else '—' for col in columns])
        cells = []
        for col in columns:
            ra, rb = rep.d.get(col.get(a)), rep.d.get(col.get(b))
            seeds = [x for x in ra or {} if x in (rb or {})]
            cells.append(f'{sum(float(ra[x][rep.m].mean()) > float(rb[x][rep.m].mean()) for x in seeds)}/{len(seeds)}'
                         if seeds else '—')
        rows.append([f'{a}: seeds above its base rule'] + cells)
    return f'### {title}\n\n' + (note + '\n\n' if note else '') + table(['method'] + labels, rows)


def build(roots, out_path):
    notes, devices = [], defaultdict(int)
    old = sorted((WORKTREE / 'experiments' / 'runs_ws_paper' / 'kaggle').glob('*/results.zip'))
    new = [r / 'ws_paper' for r in roots if (r / 'ws_paper').is_dir()]
    data, meta = S.load(old + new)
    long_runs = sorted((WORKTREE / 'experiments' / 'runs_ws_paper' / 'config_check').glob('chk_rpp_it100_*'))
    long_runs += [r / 'ws_rpp_it100' for r in roots if (r / 'ws_rpp_it100').is_dir()]
    for key, runs in S.load(long_runs)[0].items():
        if key[4] == 'WS-option':
            data[key[:4] + ('WS-option 20x100',)] = runs
    routing = defaultdict(dict)
    load_flat(roots, data, routing, notes, devices)
    load_routing(roots, routing, notes)
    intact = defaultdict(list)
    load_intact(roots, data, routing, notes, intact)
    rep, rr = S.Report(data, 0), Routing(routing)
    more = ('INTACT',) + REFS

    parts = ['# Baselines on AIM, RPP, DSIRP and DDWP', '',
             'Generated by `experiments/flat_dqn/report.py`.  A trained policy is shown as mean ± sd across training '
             'seeds (number of seeds) of the per-seed mean over the test set.  "vs best" is the paired difference to '
             'the best non-learned baseline on the same test instances, ± its standard error over instances.', '']
    summary = RUNS / 'REPORT_SUMMARY.md'                  # hand-written reading of the tables, kept across rebuilds
    if summary.exists():
        parts += [summary.read_text(encoding='utf-8').rstrip(), '']
    heur = S.HEUR
    cols = [{**{h: ('aim', T, K, 200, h) for h in heur}, **{p: ('aim', T, K, 200, p) for p in ('WS-option', 'flat-DQN') + more}}
            for T, K in TK]
    graph_cells = [(f'AIM n=200, T={T}, K={K}', col, f'aim_T{T}_K{K}_n200', list(heur) + ['WS-option', 'flat-DQN'], ('aim', 200, T, K))
                   for (T, K), col in zip(TK, cols)]
    parts += ['## AIM (higher is better)', '',
              graph_section('n = 200, trained and tested on the same (T, K)', rep, cols, [f'T={T}, K={K}' for T, K in TK],
                            ['WS-option', 'flat-DQN', 'INTACT'], heur, refs=REFS), '']
    cols = [{**{h: ('aim', 10, 20, n, h) for h in heur}, 'WS-option': ('aim-gen', 10, 20, n, 'WS-option'),
             'flat-DQN': ('aim-gen', 10, 20, n, 'flat-DQN')} for n in GEN_N]
    parts += [graph_section('Trained on 50-100 nodes, T=10, K=20, tested on larger graphs', rep, cols,
                            [f'n={n}' for n in GEN_N], ['WS-option', 'flat-DQN'], heur), '']
    big = [f'T={T}, K={K}' for T, K in TK_LARGE]
    note = (f'{N_TEST_LARGE} test instances, the first {N_TEST_LARGE} of the stream that the smaller sizes use.  '
            '(10, 25) and (10, 50) differ in budget only, (10, 25) and (20, 25) in horizon only; '
            '(20, 10) has fewer budget units than days.')
    cols = [{**{h: ('aim', T, K, N_LARGE, h) for h in heur}, **{p: ('aim', T, K, N_LARGE, p) for p in ('WS-option', 'flat-DQN') + more}}
            for T, K in TK_LARGE]
    graph_cells += [(f'AIM n={N_LARGE}, T={T}, K={K}', col, f'aim_T{T}_K{K}_n{N_LARGE}', list(heur) + ['WS-option', 'flat-DQN'],
                     ('aim', N_LARGE, T, K)) for (T, K), col in zip(TK_LARGE, cols)]
    parts += [graph_section(f'n = {N_LARGE:,}, trained and tested on the same (T, K)', rep, cols, big,
                            ['WS-option', 'flat-DQN', 'INTACT'], heur, note, refs=REFS), '']
    base = ['greedy', 'GA-replayed']
    learned = ['WS-option', 'WS-option 20x100', 'flat-DQN']
    cols = [{p: ('rpp', T, K, 100, p) for p in base + learned + ['GA'] + list(more)} for T, K in TK]
    graph_cells += [(f'RPP n=100, T={T}, K={K}', col, None, base + ['WS-option', 'flat-DQN'], ('rpp', 100, T, K))
                    for (T, K), col in zip(TK, cols)]
    parts += ['## RPP (higher is better)', '',
              graph_section('n = 100, trained and tested on the same (T, K)', rep, cols, [f'T={T}, K={K}' for T, K in TK],
                            learned + ['INTACT'], base, 'WS-option is 20 epochs of 10 episodes; "20x100" is 20 epochs of 100 episodes. '
                            'GA-replayed is the plan of the authors\' GA run through the environment.', refs=REFS), '']
    cols = [{p: ('rpp', 10, 20, n, p) for p in base + ['WS-option', 'flat-DQN']} for n in GEN_N]
    parts += [graph_section('Model of n = 100, T=10, K=20, tested on larger maps', rep, cols, [f'n={n}' for n in GEN_N],
                            ['WS-option', 'flat-DQN'], base), '']
    def own(n, T, K):                                     # baselines by test size, learned models by training size
        return {**{p: ('rpp', T, K, n, p) for p in base + ['GA']},
                **{p: (f'rpp-n{n}', T, K, n, p) for p in ('WS-option', 'flat-DQN') + more}}

    graph_cells += [(f'RPP n={n}, T={T}, K={K}', own(n, T, K), None, base + ['WS-option', 'flat-DQN'], ('rpp', n, T, K))
                    for n, grid in ((N_MID, TK), (N_LARGE, TK_LARGE)) for T, K in grid]
    parts += [graph_section(f'n = {N_MID}, trained and tested on the same (T, K)', rep, [own(N_MID, T, K) for T, K in TK],
                            [f'T={T}, K={K}' for T, K in TK], ['WS-option', 'flat-DQN', 'INTACT'], base,
                            '100 test instances.  The (T, K) are those of the n = 100 table.', refs=REFS), '']
    parts += [graph_section(f'n = {N_LARGE:,}, trained and tested on the same (T, K)', rep,
                            [own(N_LARGE, T, K) for T, K in TK_LARGE], big, ['WS-option', 'flat-DQN', 'INTACT'], base, note,
                            refs=REFS), '']
    for problem, unit in (('dsirp', 'cost over 30 instances'), ('ddwp', 'driving time over 60 episodes')):
        settings = SETTINGS[problem]
        rows = [[rule] + [rr.cell((problem, s, rule)) for s in settings] for rule in RULES[problem]]
        have = [m for m in more if any(routing.get((problem, s, m)) for s in settings)]
        for method in ['WS-option', 'flat-DQN'] + have:
            rows.append([method] + [rr.cell((problem, s, method)) for s in settings])
        rows.append(['best rule'] + [rr.best_rule(problem, s) or '—' for s in settings])
        for method in ['WS-option', 'flat-DQN'] + have[:1]:
            pairs = [rr.paired((problem, s, method), problem, s) for s in settings]
            rows.append([f'{method} vs best rule'] + [p[0] for p in pairs])
            rows.append([f'{method}: seeds cheaper than the best rule'] + [p[1] for p in pairs])
        if 'INTACT' in have and REFS[0] in have:

            def vs_base(s):
                ra, rb = routing.get((problem, s, 'INTACT')), routing.get((problem, s, REFS[0]))
                seeds = [x for x in ra or {} if x in (rb or {})]
                if not seeds:
                    return '—', '—'
                order = [k for k in rr.order(problem, s) if all(k in ra[x] and k in rb[x] for x in seeds)]
                d = (np.mean([[ra[x][k] for k in order] for x in seeds], axis=0)
                     - np.mean([[rb[x][k] for k in order] for x in seeds], axis=0))
                better = sum(np.mean([ra[x][k] for k in order]) < np.mean([rb[x][k] for k in order]) for x in seeds)
                return f'{d.mean():+,.0f} ± {d.std(ddof=1) / np.sqrt(len(d)):,.0f}', f'{better}/{len(seeds)}'

            pairs = [vs_base(s) for s in settings]
            rows.append(['INTACT vs its base rule'] + [p[0] for p in pairs])
            rows.append(['INTACT: seeds cheaper than its base rule'] + [p[1] for p in pairs])
        parts += [f'## {problem.upper()} (lower is better, {unit})', '', table(['method'] + list(settings), rows), '']
        if problem == 'dsirp':
            parts += ['`n20` and `n50` have 20 and 50 customers.  The released benchmark has 10 customers in every instance; '
                      'these instances are drawn by `experiments/flat_dqn/dsirp_gen.py` from the recipe of the DSIRP paper, '
                      'and their tours are heuristic instead of exact.', '',
                      'Where the cost comes from: travel / holding / shortage, mean per instance (seeds pooled; the same '
                      'training seed can appear twice when it was run in two places).', '',
                      routing_detail(roots, problem, ['travel', 'holding', 'shortage']), '']
        else:
            parts += ['Routes per episode, mean (seeds pooled).', '', routing_detail(roots, problem, ['routes']), '']
    parts += intact_section(intact, rep, rr)
    parts += control_section(rep, rr, routing, intact, graph_cells, load_controls())
    parts += schedule_section(schedules(old + new, long_runs, roots))

    want = 10
    short = []
    for key in sorted(k for k in data if k[4] in ('WS-option', 'WS-option 20x100', 'flat-DQN', 'INTACT')):
        if len(data[key]) != want and not key[0].startswith('aim-sleep'):
            short.append(f'{key[0]} T={key[1]} K={key[2]} n={key[3]} {key[4]}: {len(data[key])} seeds')
    for problem, n, grid in (('aim', N_LARGE, TK_LARGE), ('rpp', N_LARGE, TK_LARGE), ('rpp', N_MID, TK)):
        for T, K in grid:                                 # cells of the larger tables with no run at all
            for method in ('WS-option', 'flat-DQN'):
                if (f'rpp-n{n}' if problem == 'rpp' else problem, T, K, n, method) not in data:
                    short.append(f'{problem} T={T} K={K} n={n} {method}: 0 seeds')
            if not any((problem, T, K, n, b) in data for b in heur + base):
                short.append(f'{problem} T={T} K={K} n={n}: no non-learned baseline')
    for problem, n, grid in (('aim', 200, TK), ('rpp', 100, TK), ('rpp', N_MID, TK), ('aim', N_LARGE, TK_LARGE), ('rpp', N_LARGE, TK_LARGE)):
        for T, K in grid:
            if (problem if problem == 'aim' or n == 100 else f'rpp-n{n}', T, K, n, 'INTACT') not in data:
                short.append(f'{problem} T={T} K={K} n={n} INTACT: 0 seeds')
    for problem, settings in SETTINGS.items():
        for s in settings:
            for method in ('WS-option', 'flat-DQN', 'INTACT'):
                n = len(routing.get((problem, s, method), {}))
                if n != want:
                    short.append(f'{problem} {s} {method}: {n} seeds')
    if short:
        parts.insert(3, f'**Not complete yet:** {len(short)} cells have fewer than {want} training seeds; they are listed '
                        'under "What is missing".  Their numbers will change.\n')
    parts += ['## What is missing', '', '\n'.join(f'- {x}' for x in short) if short else f'Every cell has {want} seeds.', '',
              '## Notes', '',
              '- Runs come from two machines (a laptop and Kaggle kernels).  The test sets are identical on both, but '
              'training with the same seed is not bit-identical across them.',
              f'- Flat DQN runs by device: {dict(devices)}.',
              f'- AIM / RPP result files read: {meta["jobs"]} jobs.'] + [f'- {n}' for n in notes]
    if meta['flags']:
        parts += [f'- Runs with constraint violations or unspent budget flags: {len(meta["flags"])} (see the run folders).']
    text = '\n'.join(parts) + '\n'
    Path(out_path).write_text(text, encoding='utf-8', newline='\n')
    print(f'wrote {out_path}: {len(short)} cells below {want} seeds, {len(notes)} notes')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--unpack', action='store_true')
    ap.add_argument('--out', default=str(RUNS / 'REPORT.md'))
    ap.add_argument('--roots', nargs='*', default=None)
    a = ap.parse_args()
    if a.unpack:
        unpack()
    else:
        found = [RUNS] + sorted(p for p in (RUNS / 'kaggle_unpacked').glob('*') if p.is_dir())
        build([Path(r) for r in a.roots] if a.roots else found, a.out)
