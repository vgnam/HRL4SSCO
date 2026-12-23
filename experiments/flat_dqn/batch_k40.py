#!/usr/bin/env python
"""One more column for the n = 200 tables of AIM and RPP (SOP): (T, K) = (10, 40), trained and tested on it.

Same protocol as waves 7 and 8 of batch.py (2,000 training episodes, seeds 42-51, 100 test instances), plus
WS-option with 200 episodes, because the RPP table reports the better of its two budgets.  The jobs live here
and not in batch.py so that a round that is being edited there is not disturbed.  All options of batch.py work:

    python batch_k40.py --list
    python batch_k40.py --out experiments/runs_k40 --only base_,rules_ --workers 4     # the rules, on this machine

On Kaggle: kaggle_k40.py.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch  # noqa: E402

T, K, N = 10, 40, 200
WAVE = 11
# minutes on one Kaggle core with 4 jobs at a time, extrapolated from (10, 10), (10, 20), (10, 30) of waves 7 and 8
MINUTES = dict(aim=dict(ws2k=125, ws200=16, flat=70, rl=50), rpp=dict(ws2k=35, ws200=5, flat=85, rl=50))


def job_list(out, seeds=(), device='cpu'):
    out, py = Path(out), [sys.executable, '-B']
    driver = batch.WORKTREE / 'experiments' / 'ws_paper' / 'ws_paper.py'
    jobs = []

    def add(job_id, cmd, done, minutes):
        jobs.append(dict(id=job_id, cmd=[str(c) for c in py + cmd], done=str(done), minutes=minutes, wave=WAVE))

    def paper(job, folder, minutes, prefix=''):
        add(prefix + job['id'], [driver, '--one', json.dumps(job), '--out', out / folder, '--src', batch.WORKTREE, '--threads', 1],
            out / folder / job['id'] / 'result.json', minutes)

    for s in batch.ROUTING_SEEDS:                         # one seed after the other: a stopped round leaves complete seeds
        for problem in ('aim', 'rpp'):
            m = MINUTES[problem]
            name = f'{problem}{N}_T{T}_K{K}_s{s}'
            size = ['--problem', problem, '--n', N, '--T', T, '--K', K, '--seed', s]
            job = dict(id=f'{problem}{N}_ws_T{T}_K{K}_s{s}', kind=f'{problem}_ws', T=T, K=K, seed=s, n_train=N, test_n=[N],
                       n_test={str(N): 100}, epochs=20)
            if problem == 'aim':
                job.update(sleep=[1, 2], pairs='ws')
            paper(dict(job, iters=100), 'ws_paper_e2000', m['ws2k'], 'ws2k_')
            paper(dict(job, iters=10), 'ws_paper_e200', m['ws200'], 'ws200_')
            folder = out / 'flat_dqn_e2000_u4' / name
            add(f'flat2k4_{name}', [HERE / 'run.py', *size, '--episodes', 2000, '--learn-every', 4,
                                    *(['--device', device] if device != 'cpu' else []), '--out', folder], folder / 'result.json', m['flat'])
            folder = out / 'intact_rl_e2000' / name
            add(f'rl2k_{name}', [HERE.parent / 'intact' / 'main_rl.py', *size, '--init', 'none', '--episodes', 2000,
                                 *batch.RL_SETTINGS[2000], '--out', folder], folder / 'result.json', m['rl'])
    for problem in ('aim', 'rpp'):                        # no training: the paper's heuristics, greedy, GA
        paper(dict(id=f'{problem}{N}_base_T{T}_K{K}', kind=f'{problem}_base', n=N, T=T, K=K, n_test=100), 'ws_paper', 10, 'base_')
    folder = out / 'controls'                             # greedy on the effect features (AIM); controls.py adds the cell folder
    add('rules_aim', [HERE.parent / 'intact' / 'controls.py', '--problem', 'aim', '--T', T, '--K', K, '--n', N, '--out', folder],
        folder / f'aim_T{T}_K{K}_n{N}' / 'result.json', 10)
    return jobs


if __name__ == '__main__':
    batch.job_list = job_list
    sys.exit(batch.main())
