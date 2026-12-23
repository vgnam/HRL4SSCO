#!/usr/bin/env python
"""Run the baseline jobs of experiments/BASELINE_PLAN.md on this machine, a few at a time.

    python batch.py --list
    python batch.py --workers 6                 # everything that is not finished yet
    python batch.py --only flat_aim,rules       # jobs whose id starts with one of these
    python batch.py --wave 2 --workers 4        # only the jobs added in the second wave
    python batch.py --ids a,b --device auto     # exactly these jobs, flat DQN on a GPU when there is one

Main benchmarks: AIM, RPP, DSIRP, DDWP.
Wave 1: flat DQN on AIM and RPP (5 seeds), WS-option on RPP with 100 episodes per epoch, and the first
        setting of DSIRP and DDWP with seeds 42-46.
Wave 2: DSIRP and DDWP on four settings each (routing_configs.py), trained and tested on the same
        setting, seeds 42-51 for WS-option and the flat DQN.
Wave 3: seeds 47-51 for AIM and RPP (WS-option as in ws_paper.py, WS-option on RPP with 100 episodes
        per epoch, flat DQN), so that every benchmark has ten training seeds.
Wave 4: larger instances, ten seeds.  AIM and RPP trained and tested on 500 nodes with
        (T, K) = (10, 25), (10, 50), (20, 10), (20, 25) and 100 test instances; DSIRP with 20 and 50
        customers (instances drawn by dsirp_gen.py).
Wave 5: RPP trained and tested on 200 nodes with the (T, K) of the n = 100 table.
Wave 6: INTACT (experiments/intact/main.py) on every table: AIM n = 200 and 500, RPP n = 100, 200 and
        500, six DSIRP settings, four DDWP settings, ten seeds each.

A job is skipped when its result file exists, so the command can be repeated after an interruption.
Several copies may run at once: a job is claimed with a file in <out>/logs before it starts.  After
a copy was killed, run with --clear-claims once (while no copy is running).  Nothing is written
outside --out.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
SEEDS = (42, 43, 44, 45, 46)
TK = ((10, 10), (10, 20), (10, 30), (20, 10))
GEN_N = '200,400,700,1000'
ROUTING_SEEDS = tuple(range(42, 52))
LARGE_MINUTES = dict(n20=(6, 20), n50=(15, 60))           # WS-option, flat DQN: minutes on one laptop core
SETTINGS = dict(dsirp=('p200_h10', 'p400_h10', 'p200_h6', 'p400_h6', 'n20', 'n50'), ddwp=('TW2', 'TW8', 'DL2', 'TW2u'))
LARGE = ('n20', 'n50')                                    # settings added in wave 4
TK_LARGE = ((10, 25), (10, 50), (20, 10), (20, 25))       # AIM and RPP on 500 nodes: two horizons, K = 2%..10% of the nodes
N_LARGE, N_TEST_LARGE = 500, 100
N_MID = 200                                               # RPP also on 200 nodes, with the (T, K) of the n = 100 table


def main_checkout():
    parts = HERE.parts
    return Path(*parts[:parts.index('.claude')]) if '.claude' in parts else WORKTREE


def job_list(out, seeds, device='cpu'):
    py, main = [sys.executable, '-B'], main_checkout()
    flat = out / 'flat_dqn'
    jobs = []

    def add(job_id, cmd, done, minutes, wave=1):
        jobs.append(dict(id=job_id, cmd=[str(c) for c in cmd], done=str(done), minutes=minutes, wave=wave))

    def gpu(problem, setting=''):                         # on DSIRP with 10 customers the flat DQN is faster on the CPU
        return ['--device', device] if device != 'cpu' and (problem != 'dsirp' or setting in LARGE) else []

    def flat_job(name, minutes, *args, wave=1):
        add(f'flat_{name}', py + [HERE / 'run.py', *args, *gpu(args[1]), '--out', flat / name],
            flat / name / 'result.json', minutes, wave)

    for s in seeds:                                       # longest first
        flat_job(f'ddwp_s{s}', 45, '--problem', 'ddwp', '--seed', s, '--max-updates-per-day', 16)
    for T, K in ((10, 10), (20, 10)):                     # WS-option with 100 episodes per epoch; (10,20), (10,30) exist
        for s in seeds:
            job = dict(id=f'rpp_ws_it100_T{T}_K{K}_s{s}', kind='rpp_ws', T=T, K=K, seed=s, n_train=100,
                       test_n=[100], n_test={'100': 100}, epochs=20, iters=100)
            folder = out / 'ws_rpp_it100'
            add(job['id'], py + [WORKTREE / 'experiments/ws_paper/ws_paper.py', '--one', json.dumps(job), '--out',
                                 folder, '--src', WORKTREE, '--threads', 1], folder / job['id'] / 'result.json', 17)
    for T, K in TK:
        for s in seeds:
            flat_job(f'aim_T{T}_K{K}_s{s}', 10, '--problem', 'aim', '--T', T, '--K', K, '--seed', s)
    for s in seeds:
        flat_job(f'aim_gen_T10_K20_s{s}', 8, '--problem', 'aim', '--T', 10, '--K', 20, '--seed', s,
                 '--n-train', '50,100', '--test-sizes', GEN_N)
    for T, K in TK:
        for s in seeds:
            extra = ['--test-sizes', '100,' + GEN_N] if (T, K) == (10, 20) else []
            flat_job(f'rpp_T{T}_K{K}_s{s}', 9, '--problem', 'rpp', '--T', T, '--K', K, '--seed', s, *extra)
    for s in seeds:
        flat_job(f'dsirp_s{s}', 5, '--problem', 'dsirp', '--seed', s)
    ws = out / 'ws_routing'
    for task, minutes in (('ddwp', 8), ('dsirp', 2)):
        for s in seeds:
            if s == 42:                                   # seed 42 was run in the main checkout
                continue
            add(f'ws_{task}_s{s}', py + [HERE / 'ws_routing_seed.py', main, task, s, ws],
                ws / 'experiments/runs' / f'ws_routing_{s}' / task / 'test.csv', minutes)
    for task in ('ddwp', 'dsirp'):
        add(f'rules_{task}', py + [HERE / 'rules.py', '--problem', task, '--out', out / 'rules' / task],
            out / 'rules' / task / 'result.json', 2)

    # ---- wave 2: four settings of DSIRP and DDWP, 10 seeds, quick jobs first
    def tag(task, setting):                               # the first setting keeps the names of wave 1
        return task if setting == SETTINGS[task][0] else f'{task}_{setting}'

    def is_new(task, setting, s):                         # not already a job of wave 1
        return setting != SETTINGS[task][0] or s not in seeds

    for task in ('dsirp', 'ddwp'):
        for setting in SETTINGS[task][1:]:
            name = tag(task, setting)
            add(f'rules_{name}', py + [HERE / 'rules.py', '--problem', task, '--config', setting, '--out',
                                       out / 'rules' / name], out / 'rules' / name / 'result.json', 2,
                wave=4 if setting in LARGE else 2)
    for task, ws_minutes, flat_minutes, extra in (('dsirp', 2, 5, []), ('ddwp', 8, 47, ['--max-updates-per-day', 16])):
        for kind in ('ws', 'flat'):
            for setting in SETTINGS[task]:
                name = tag(task, setting)
                wave = 4 if setting in LARGE else 2
                ws_min, flat_min = LARGE_MINUTES.get(setting, (ws_minutes, flat_minutes))
                for s in ROUTING_SEEDS:
                    if kind == 'ws' and (is_new(task, setting, s) or s == 42):
                        folder = out / ('ws_routing' if name == task else f'ws_routing_{setting}')
                        add(f'ws_{name}_s{s}', py + [HERE / 'ws_routing_seed.py', main, task, s, folder, setting],
                            folder / 'experiments/runs' / f'ws_routing_{s}' / task / 'test.csv', ws_min, wave=wave)
                    if kind == 'flat' and is_new(task, setting, s):
                        add(f'flat_{name}_s{s}', py + [HERE / 'run.py', '--problem', task, '--seed', s, '--config',
                                                       setting, *extra, *gpu(task, setting), '--out', flat / f'{name}_s{s}'],
                            flat / f'{name}_s{s}' / 'result.json', flat_min, wave=wave)

    # ---- wave 3: seeds 47-51 on AIM and RPP
    more = [s for s in ROUTING_SEEDS if s not in seeds]
    if more:
        driver = WORKTREE / 'experiments' / 'ws_paper' / 'ws_paper.py'
        sys.path.insert(0, str(driver.parent))
        from ws_paper import job_list as paper_jobs

        def paper_job(job, folder, minutes):
            add(job['id'], py + [driver, '--one', json.dumps(job), '--out', folder, '--src', WORKTREE, '--threads', 1],
                folder / job['id'] / 'result.json', minutes, wave=3)

        for job in paper_jobs('aim+gen+rpp', more, 100, 100, 20, 10):     # the protocol of seeds 42-46
            if job['id'].startswith(('aim_ws_', 'aim_gen_', 'rpp_ws_')):
                paper_job(job, out / 'ws_paper', job['cost'] / 60)
        for T, K in TK:
            for s in more:
                paper_job(dict(id=f'rpp_ws_it100_T{T}_K{K}_s{s}', kind='rpp_ws', T=T, K=K, seed=s, n_train=100,
                               test_n=[100], n_test={'100': 100}, epochs=20, iters=100), out / 'ws_rpp_it100', 17)
        for T, K in TK:
            for s in more:
                flat_job(f'aim_T{T}_K{K}_s{s}', 10, '--problem', 'aim', '--T', T, '--K', K, '--seed', s, wave=3)
                extra = ['--test-sizes', '100,' + GEN_N] if (T, K) == (10, 20) else []
                flat_job(f'rpp_T{T}_K{K}_s{s}', 9, '--problem', 'rpp', '--T', T, '--K', K, '--seed', s, *extra, wave=3)
        for s in more:
            flat_job(f'aim_gen_T10_K20_s{s}', 8, '--problem', 'aim', '--T', 10, '--K', 20, '--seed', s,
                     '--n-train', '50,100', '--test-sizes', GEN_N, wave=3)

    # ---- wave 4: AIM and RPP trained and tested on N_LARGE nodes (the DSIRP sizes are added above)
    driver = WORKTREE / 'experiments' / 'ws_paper' / 'ws_paper.py'
    n, tests = N_LARGE, {str(N_LARGE): N_TEST_LARGE}

    def large(job, minutes):
        folder = out / 'ws_paper'
        add(job['id'], py + [driver, '--one', json.dumps(job), '--out', folder, '--src', WORKTREE, '--threads', 1],
            folder / job['id'] / 'result.json', minutes, wave=4)

    for T, K in TK_LARGE:
        steps = K + T                                     # minutes: measured at n = 500 on a loaded laptop, about a Kaggle core
        for s in ROUTING_SEEDS:
            large(dict(id=f'aim{n}_ws_T{T}_K{K}_s{s}', kind='aim_ws', T=T, K=K, seed=s, n_train=n, sleep=[1, 2],
                       test_n=[n], n_test=tests, pairs='ws', epochs=20, iters=10),
                  6 + .23 * steps + N_TEST_LARGE * (7 + .78 * K) / 60)
            large(dict(id=f'rpp{n}_ws_T{T}_K{K}_s{s}', kind='rpp_ws', T=T, K=K, seed=s, n_train=n, test_n=[n],
                       n_test=tests, epochs=20, iters=10), .61 * steps)
            for problem, minutes in (('aim', .55), ('rpp', .35)):          # on a shared GPU
                flat_job(f'{problem}{n}_T{T}_K{K}_s{s}', minutes * steps, '--problem', problem, '--n', n, '--T', T, '--K', K,
                         '--seed', s, '--n-test', N_TEST_LARGE, wave=4)
        large(dict(id=f'aim{n}_base_T{T}_K{K}', kind='aim_base', n=n, T=T, K=K, n_test=N_TEST_LARGE), 2)
        large(dict(id=f'rpp{n}_base_T{T}_K{K}', kind='rpp_base', n=n, T=T, K=K, n_test=N_TEST_LARGE), 1.2 * steps)

    # ---- wave 5: RPP trained and tested on N_MID nodes
    def mid(job, minutes):
        folder = out / 'ws_paper'
        add(job['id'], py + [driver, '--one', json.dumps(job), '--out', folder, '--src', WORKTREE, '--threads', 1],
            folder / job['id'] / 'result.json', minutes, wave=5)

    n, tests = N_MID, {str(N_MID): 100}
    for T, K in TK:
        steps = K + T
        for s in ROUTING_SEEDS:
            mid(dict(id=f'rpp{n}_ws_T{T}_K{K}_s{s}', kind='rpp_ws', T=T, K=K, seed=s, n_train=n, test_n=[n],
                     n_test=tests, epochs=20, iters=10), .3 * steps)
            flat_job(f'rpp{n}_T{T}_K{K}_s{s}', .2 * steps, '--problem', 'rpp', '--n', n, '--T', T, '--K', K,
                     '--seed', s, wave=5)
        mid(dict(id=f'rpp{n}_base_T{T}_K{K}', kind='rpp_base', n=n, T=T, K=K, n_test=100), steps)

    # ---- wave 6: INTACT (experiments/intact) on every table of the report; the online teacher plays the test set too
    intact = out / 'intact'

    def intact_job(name, minutes, *args, kaggle=True):
        add(f'intact_{name}', py + [WORKTREE / 'experiments' / 'intact' / 'main.py', *args, '--teacher-test', 1000,
                                    '--out', intact / name], intact / name / 'result.json', minutes, wave=6)
        jobs[-1]['kaggle'] = kaggle                       # False: needs the DSIRP files of the main checkout

    for s in ROUTING_SEEDS:
        for T, K in TK:
            intact_job(f'aim_T{T}_K{K}_s{s}', 9, '--problem', 'aim', '--T', T, '--K', K, '--seed', s)
            intact_job(f'rpp_T{T}_K{K}_s{s}', 9, '--problem', 'rpp', '--T', T, '--K', K, '--seed', s)
            intact_job(f'rpp{N_MID}_T{T}_K{K}_s{s}', 12, '--problem', 'rpp', '--n', N_MID, '--T', T, '--K', K, '--seed', s)
        for task in ('dsirp', 'ddwp'):
            for setting in SETTINGS[task]:
                intact_job(f'{task}_{setting}_s{s}', dict(n20=14, n50=25).get(setting, 10 if task == 'dsirp' else 18),
                           '--problem', task, '--config', setting, '--seed', s,
                           kaggle=task == 'ddwp' or setting in LARGE)
        for T, K in TK_LARGE:
            for problem in ('aim', 'rpp'):
                intact_job(f'{problem}{N_LARGE}_T{T}_K{K}_s{s}', 30, '--problem', problem, '--n', N_LARGE, '--T', T,
                           '--K', K, '--seed', s, '--n-test', N_TEST_LARGE)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(WORKTREE / 'experiments' / 'runs_baselines'))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--only', default='', help='comma-separated prefixes of job ids')
    ap.add_argument('--ids', default='', help='comma-separated job ids, or @file with a JSON list; run in this order')
    ap.add_argument('--wave', type=int, default=0, help='1 to 6; 0 = all')
    ap.add_argument('--device', default='cpu', help='cpu, cuda or auto for the flat DQN (not used on DSIRP)')
    ap.add_argument('--stop-after-hours', type=float, default=0, help='start no new job after this long')
    ap.add_argument('--archive', default='', help='zip of --out, refreshed after every job')
    ap.add_argument('--echo', type=int, default=0, help='print the last lines of every finished job')
    ap.add_argument('--clear-claims', action='store_true', help='forget the claims of unfinished jobs, then exit')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    jobs = job_list(out, [int(s) for s in a.seeds.split(',')], a.device)
    if a.only:
        jobs = [j for j in jobs if j['id'].startswith(tuple(a.only.split(',')))]
    if a.ids:
        ids = json.loads(Path(a.ids[1:]).read_text()) if a.ids.startswith('@') else a.ids.split(',')
        by_id = {j['id']: j for j in jobs}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f'unknown job ids: {unknown}')
        jobs = [by_id[i] for i in ids]
    if a.wave:
        jobs = [j for j in jobs if j['wave'] == a.wave]
    todo = [j for j in jobs if not Path(j['done']).exists()]
    if a.clear_claims:
        gone = [j['id'] for j in todo if (out / 'logs' / (j['id'] + '.claim')).exists()]
        for job_id in gone:
            (out / 'logs' / (job_id + '.claim')).unlink()
        return print('cleared', len(gone), 'claims')
    if a.list:
        for j in jobs:
            print(('done ' if j not in todo else 'todo ') + j['id'], '~%d min' % j['minutes'])
        return print(f'{len(jobs)} jobs, {len(todo)} to run, about {sum(j["minutes"] for j in todo) / 60:.1f} CPU-hours')
    logs = out / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock, t0, failed, skipped = threading.Lock(), time.time(), [], []
    print(f'{len(todo)} of {len(jobs)} jobs to run, {a.workers} workers, out={out}', flush=True)

    def archive():
        try:
            with zipfile.ZipFile(a.archive + '.tmp', 'w', zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob('*')):
                    if f.is_file() and f.suffix != '.claim':
                        z.write(f, f.relative_to(out).as_posix())
            os.replace(a.archive + '.tmp', a.archive)
        except OSError as e:                              # a file of a running job changed under us; next time
            print('archive not refreshed:', e, flush=True)

    def launch(job):
        if a.stop_after_hours and time.time() - t0 > a.stop_after_hours * 3600:
            return skipped.append(job['id'])
        claim = logs / (job['id'] + '.claim')
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return                                        # another copy of this script has it
        if Path(job['done']).exists():
            return
        start = time.time()
        with open(logs / (job['id'] + '.log'), 'w', encoding='utf-8') as log:
            rc = subprocess.run(job['cmd'], stdout=log, stderr=subprocess.STDOUT, cwd=str(WORKTREE)).returncode
        ok = rc == 0 and Path(job['done']).exists()
        if not ok:
            claim.unlink(missing_ok=True)
        with lock:
            print(f'[{(time.time() - t0) / 60:7.1f} min] {job["id"]:30s} rc={rc} {"ok" if ok else "FAILED"} '
                  f'{time.time() - start:6.0f}s', flush=True)
            text = (logs / (job['id'] + '.log')).read_text(encoding='utf-8', errors='replace')
            if not ok:
                failed.append(job['id'])
                print(text[-2500:], flush=True)
            elif a.echo:
                print('\n'.join('      ' + line[:240] for line in text.splitlines()[-a.echo:]), flush=True)
            if a.archive:
                archive()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(launch, todo))
    print(f'FINISHED {len(todo) - len(failed) - len(skipped)}/{len(todo)} ok in {(time.time() - t0) / 60:.1f} min; '
          f'failed: {failed}; not started: {skipped}', flush=True)
    return 1 if failed or skipped else 0


if __name__ == '__main__':
    sys.exit(main())
