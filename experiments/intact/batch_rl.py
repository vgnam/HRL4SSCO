#!/usr/bin/env python
"""Runs main_rl.py on several cells and seeds, a few processes at a time; finished runs are skipped.

    python batch_rl.py --cells aim_T20_K10 rpp_T20_K10 --seeds 42 43 --inits warm none --workers 8 --out ../runs_rl/pilot

A cell is named as in the INTACT runs: aim_/aim500_/rpp_/rpp200_/rpp500_T<T>_K<K>, dsirp_<config>, ddwp_<config>.
--runs is the folder searched for the imitation-trained runs that `warm` starts from (<cell>_s<seed>).
"""
import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = dict(aim=200, aim500=500, rpp=100, rpp200=200, rpp500=500)


def arguments(cell):
    m = re.fullmatch(r'(aim|rpp)(\d*)_T(\d+)_K(\d+)', cell)
    if m:
        return ['--problem', m[1], '--n', str(NODES[m[1] + m[2]]), '--T', m[3], '--K', m[4]]
    name, config = cell.split('_', 1)
    return ['--problem', name, '--config', config]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--inits', nargs='+', default=['warm'], choices=['warm', 'none'])
    ap.add_argument('--episodes', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default='')
    ap.add_argument('--set', nargs='*', default=[])
    a = ap.parse_args()
    found = {p.parent.name: p.parent for p in Path(a.runs).rglob('model.pt')} if a.runs else {}
    jobs = []
    for seed in a.seeds:
        for cell in a.cells:
            for init in a.inits:
                out = Path(a.out).resolve() / f'{cell}_{init}_s{seed}'
                if not (out / 'result.json').exists():
                    jobs.append((out, [sys.executable, '-B', str(HERE / 'main_rl.py'), *arguments(cell), '--seed', str(seed),
                                       '--episodes', str(a.episodes), '--n-test', str(a.n_test), '--init', str(found[f'{cell}_s{seed}']) if init == 'warm' else 'none',
                                       '--out', str(out), *(['--set', *a.set] if a.set else [])]))

    def run(job):
        out, cmd = job
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with open(out / 'stdout.txt', 'w') as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        last = (out / 'stdout.txt').read_text().strip().splitlines()[-1:]
        print(f'{out.name}: exit {code}, {time.perf_counter() - t0:.0f}s, {last}', flush=True)
        return code

    with ThreadPoolExecutor(a.workers) as pool:
        sys.exit(max(pool.map(run, jobs), default=0))


if __name__ == '__main__':
    main()
