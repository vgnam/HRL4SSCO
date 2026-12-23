#!/usr/bin/env python
"""Push and collect the jobs of batch_n100.py with the driver of kaggle_batch.py (CPU kernels only, no GPU quota).

    python kaggle_n100.py plan  --kernels 6
    python kaggle_n100.py push  --kernels 6 --accounts 2,3,4,5,6,7 --tokens F
    python kaggle_n100.py watch --tokens F [--once]
    python kaggle_n100.py payload --to DIR

As in kaggle_batch.py an account that runs anything but kernels of this project is skipped at push time.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch  # noqa: E402
import batch_n100  # noqa: E402

batch.job_list = batch_n100.job_list
import kaggle_batch as kb  # noqa: E402

RUNS = batch.WORKTREE / 'experiments' / 'runs_n100'
OLD, NEW = "/experiments/flat_dqn/batch.py'", "/experiments/flat_dqn/batch_n100.py'"
assert kb.KERNEL.count(OLD) == 1
kb.KERNEL = kb.KERNEL.replace(OLD, NEW)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'push', 'watch', 'logs', 'payload'])
    ap.add_argument('--kernels', type=int, default=6)
    ap.add_argument('--accounts', default='')
    ap.add_argument('--tokens')
    ap.add_argument('--to', default='')
    ap.add_argument('--tag', default='n100')
    ap.add_argument('--exclude', default='')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--tail', type=int, default=40)
    ap.add_argument('--verbose', action='store_true')
    b = ap.parse_args()
    a = argparse.Namespace(
        tokens=b.tokens, cpu=b.kernels, gpu=0, cpu_accounts=b.accounts, gpu_accounts='', exclude=b.exclude, ids='', results=str(RUNS / 'results'),
        cap_hours=10.0, gpu_cap_hours=9.0, gpu_only='-', stop_after_hours=10.5, waves=str(batch_n100.WAVE), only='flat2k4_,rl2k_,ws2k_',
        skip_pushed=True, tag=b.tag, state=str(RUNS / 'kaggle' / 'state.json'), dest=str(RUNS / 'kaggle'), to=b.to, verbose=b.verbose,
        interval=b.interval, max_hours=13, once=b.once, tail=b.tail)
    {'plan': kb.cmd_plan, 'push': kb.cmd_push, 'watch': kb.kr.cmd_watch, 'logs': kb.kr.cmd_logs, 'payload': kb.cmd_payload}[b.cmd](a)
