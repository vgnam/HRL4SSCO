#!/usr/bin/env python
"""The ISI round: WS-option, flat DQN and INTACT-RL, 2,000 training episodes, seeds 42-51, 200 test outbreaks.

    python batch_isi.py --list
    python batch_isi.py --out ../runs_isi --only rules_ --workers 4       # the rules, on this machine

All options of flat_dqn/batch.py work.  On Kaggle: kaggle_isi.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'flat_dqn'))
import batch  # noqa: E402

WAVE = 12
# (network, T, K): about 25% and 50% of the people can be screened once
CELLS = [('hospital', 10, 20), ('hospital', 10, 40), ('india', 10, 50), ('india', 10, 100), ('face', 10, 100), ('face', 10, 200),
         ('india', 20, 50), ('india', 20, 100)]
# minutes on one Kaggle core with 4 jobs at a time (guesses from short local runs)
MINUTES = dict(ws=(60, 70, 110, 130, 250, 300, 220, 240), flat=(40, 60, 85, 160, 160, 280, 100, 170), rl=(60, 70, 90, 110, 150, 200, 170, 190))


def job_list(out, seeds=(), device='cpu'):
    out, jobs = Path(out), []

    def add(job_id, folder, minutes, args):
        jobs.append(dict(id=job_id, cmd=[str(c) for c in (sys.executable, '-B', HERE / 'isi_run.py', *args, '--out', folder)],
                         done=str(folder / 'result.json'), minutes=minutes, wave=WAVE))

    for first in (True, False):                            # T = 10 for all seeds, then T = 20
        for s in batch.ROUTING_SEEDS:
            for i, (net, T, K) in enumerate(CELLS):
                if (T == 10) == first:
                    for m in ('rl', 'flat', 'ws'):
                        name = f'{net}_T{T}_K{K}_s{s}'
                        add(f'{m}_{name}', out / m / name, MINUTES[m][i], ['--method', m, '--net', net, '--T', T, '--K', K, '--seed', s])
    for net, T, K in CELLS:
        add(f'rules_{net}_T{T}_K{K}', out / 'rules' / f'{net}_T{T}_K{K}', 2, ['--method', 'rules', '--net', net, '--T', T, '--K', K])
    return jobs


if __name__ == '__main__':
    batch.job_list = job_list
    sys.exit(batch.main())
