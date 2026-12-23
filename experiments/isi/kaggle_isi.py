#!/usr/bin/env python
"""Push and collect the jobs of batch_isi.py with the driver of flat_dqn/kaggle_batch.py (CPU kernels, no GPU quota).

    python kaggle_isi.py plan  --kernels 12
    python kaggle_isi.py push  --kernels 12 --accounts 2,3 --tokens F
    python kaggle_isi.py watch --tokens F [--once]
    python kaggle_isi.py payload --to DIR

An account that runs anything but kernels of this project is skipped at push time.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
import batch  # noqa: E402
import batch_isi  # noqa: E402

batch.job_list = batch_isi.job_list
import kaggle_batch as kb  # noqa: E402

RUNS = HERE.parent / 'runs_isi'
OLD, NEW = "/experiments/flat_dqn/batch.py'", "/experiments/isi/batch_isi.py'"
assert kb.KERNEL.count(OLD) == 1
kb.KERNEL = kb.KERNEL.replace(OLD, NEW)


def bundle():
    """Only what this round needs."""
    main, exp = batch.main_checkout(), HERE.parent
    files = [(f, f'experiments/isi/{f.name}') for f in sorted(HERE.glob('*.py')) if f.name != 'kaggle_isi.py']
    files += [(f, f'experiments/isi/graphs/{f.name}') for f in sorted((HERE / 'graphs').glob('*.txt'))]
    files += [(exp / 'flat_dqn' / f, f'experiments/flat_dqn/{f}') for f in ('batch.py', 'flat_dqn.py', 'tasks.py', 'routing_configs.py')]
    files += [(exp / 'intact' / f, f'experiments/intact/{f}') for f in ('core.py', 'rl.py')]
    files += [(main / 'experiments' / f, f'experiments/{f}') for f in ('ws_routing/agent.py', 'ws_source/DSR/Network.py')]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, name in files:
            z.write(path, name)
    return buf.getvalue(), [name for _, name in files]


kb.bundle = bundle

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['status', 'plan', 'push', 'watch', 'logs', 'payload'])
    ap.add_argument('--kernels', type=int, default=12)
    ap.add_argument('--accounts', default='')
    ap.add_argument('--tokens')
    ap.add_argument('--to', default='')
    ap.add_argument('--tag', default='isi')
    ap.add_argument('--exclude', default='', help='state files whose jobs are left out')
    ap.add_argument('--ids', default='', help='push exactly these jobs as one kernel')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--tail', type=int, default=40)
    ap.add_argument('--verbose', action='store_true')
    b = ap.parse_args()
    a = argparse.Namespace(
        tokens=b.tokens, cpu=b.kernels, gpu=0, cpu_accounts=b.accounts, gpu_accounts='', exclude=b.exclude, ids=b.ids, results=str(RUNS / 'results'),
        cap_hours=10.0, gpu_cap_hours=9.0, gpu_only='-', stop_after_hours=10.5, waves=str(batch_isi.WAVE), only='rl_,flat_,ws_',
        skip_pushed=True, tag=b.tag, state=str(RUNS / 'kaggle' / 'state.json'), dest=str(RUNS / 'kaggle'), to=b.to, verbose=b.verbose,
        interval=b.interval, max_hours=13, once=b.once, tail=b.tail)
    {'status': kb.kr.cmd_status, 'plan': kb.cmd_plan, 'push': kb.cmd_push, 'watch': kb.kr.cmd_watch, 'logs': kb.kr.cmd_logs,
     'payload': kb.cmd_payload}[b.cmd](a)
