#!/usr/bin/env python
"""DSIRP with 100 customers: the three learned methods with 2,000 training episodes, seeds 42-51.

Same protocol as the 20 and 50 customers of waves 7 and 8 of batch.py.  The jobs live here and not in batch.py so
that a round that is being edited there is not disturbed.  All options of batch.py work:

    python batch_n100.py --list

On Kaggle: kaggle_n100.py.  The rules need no training and were run on this machine:
    python rules.py --problem dsirp --config n100 --out ../runs_n100/rules/dsirp_n100
    python ../intact/controls.py --problem dsirp --config n100 --out ../runs_n100/controls
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch  # noqa: E402

SETTING, WAVE = 'n100', 12
# minutes on one Kaggle core with 4 jobs at a time: the times at 50 customers x the growth measured on this machine
MINUTES = dict(flat=265, ws=120, rl=125)


def job_list(out, seeds=(), device='cpu'):
    out, py, jobs = Path(out), [sys.executable, '-B'], []

    def add(job_id, cmd, done, minutes):
        jobs.append(dict(id=job_id, cmd=[str(c) for c in py + cmd], done=str(done), minutes=minutes, wave=WAVE))

    names = [(s, f'dsirp_{SETTING}_s{s}', ['--problem', 'dsirp', '--config', SETTING, '--seed', s]) for s in batch.ROUTING_SEEDS]
    for s, name, args in names:                           # the longest jobs first: they decide when the round ends
        folder = out / 'flat_dqn_e2000_u4' / name
        add(f'flat2k4_{name}', [HERE / 'run.py', *args, '--episodes', 2000, '--learn-every', 4, '--out', folder],
            folder / 'result.json', MINUTES['flat'])
    for s, name, args in names:
        folder = out / 'intact_rl_e2000' / name
        add(f'rl2k_{name}', [HERE.parent / 'intact' / 'main_rl.py', *args, '--init', 'none', '--episodes', 2000,
                             *batch.RL_SETTINGS[2000], '--out', folder], folder / 'result.json', MINUTES['rl'])
        folder = out / f'ws_routing_e2000_dsirp_{SETTING}'
        add(f'ws2k_{name}', [HERE / 'ws_routing_seed.py', batch.main_checkout(), 'dsirp', s, folder, SETTING, 100],
            folder / 'experiments/runs' / f'ws_routing_{s}' / 'dsirp' / 'test.csv', MINUTES['ws'])
    return jobs


if __name__ == '__main__':
    batch.job_list = job_list
    sys.exit(batch.main())
