#!/usr/bin/env python
"""Run jobs of batch.py on Kaggle as private script kernels and collect the results.

Needs the `kaggle` package >= 2.0.  The token file holds one access token per line; accounts are
addressed by line number.  Tokens are never printed and never written anywhere.

  status   --tokens F                                   what every account is running, GPU quota
  payload  --to DIR                                     unpack the code bundle locally (to test it)
  plan     --cpu 6 --gpu 3 [--exclude state.json]       how the jobs are split over kernels
  push     --tokens F --cpu-accounts 1,2 --gpu-accounts 3 --cpu 4 --gpu 2 --state S [--smoke]
  watch    --tokens F --state S --dest DIR              wait, download the output of finished kernels
  logs     --tokens F --state S

Adapted from the driver of the 200-episode rounds for waves 7 to 9 of batch.py.  GPU kernels take flat
DQN jobs only (measured about 3 times faster than on a CPU; WS-option is slower on a GPU); when the GPU
quota is short the flat DQN runs on CPU kernels too.  An account that is running anything else is never
used.  DSIRP with 10 customers stays on the local machine: its 30 instances are 80 MB of JSON, too much
for a script kernel.

The bundle holds the authors' IM/ and RPP/ code, this folder, experiments/ws_paper/ws_paper.py and,
from the main checkout, experiments/ws_routing, experiments/ws_source/DSR (the networks its agent
imports), dynamic-dispatch-waves (code and the six maps) and vrplib.  pyvrp cannot be installed on
Kaggle; kaggle_stubs/ replaces it with the one data class the DDWP environment needs.
"""
import argparse
import base64
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(WORKTREE / 'experiments' / 'ws_paper')]
import batch  # noqa: E402
import kaggle_run as kr  # noqa: E402

PREFIX = 'ssco-long'              # another name than the 200-episode rounds: their kernels count as somebody else's
WORKERS = 4
KERNEL = '''# Baseline batch: unpack the code bundle and run a list of jobs of experiments/flat_dqn/batch.py.
import base64, io, json, os, subprocess, sys, zipfile
ARGS = %(args)r
IDS = %(ids)r
PAYLOAD = """%(payload)s"""
src, out = '/tmp/bb_src', '/tmp/bb_out'
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(src)
work = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.getcwd()
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[v] = '1'
import numpy, torch
print('cpu_count', os.cpu_count(), 'python', sys.version.split()[0], 'torch', torch.__version__, 'numpy',
      numpy.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
with open(src + '/ids.json', 'w') as f:
    json.dump(IDS, f)
rc = subprocess.call([sys.executable, '-u', '-B', src + '/experiments/flat_dqn/batch.py', '--out', out,
                      '--ids', '@' + src + '/ids.json', '--archive', work + '/results.zip'] + ARGS)
print('batch exit code', rc, flush=True)
'''


def bundle():
    main = batch.main_checkout()
    ddw = main / 'dynamic-dispatch-waves'
    deps = main / 'tmp' / 'ws_deps'
    files = []
    for folder in ('IM', 'RPP'):
        files += [(f, f'{folder}/{f.name}') for f in sorted((WORKTREE / folder).glob('*.py'))]
    files.append((WORKTREE / 'experiments/ws_paper/ws_paper.py', 'experiments/ws_paper/ws_paper.py'))
    files += [(f, f'experiments/flat_dqn/{f.name}') for f in sorted(HERE.glob('*.py')) if f.name != 'kaggle_batch.py']
    files += [(f, f'experiments/intact/{f.name}') for f in sorted((HERE.parent / 'intact').glob('*.py'))]
    files += [(f, f'experiments/mlco/{f.name}') for f in sorted((HERE.parent / 'mlco').glob('*.py'))]
    files.append((HERE.parent / 'prophet_unlearned.py', 'experiments/prophet_unlearned.py'))   # intact/aim.py imports it
    for folder in ('experiments/ws_routing', 'experiments/ws_source/DSR'):
        files += [(f, f'{folder}/{f.name}') for f in sorted((main / folder).glob('*.py'))]
    for pattern in ('ddwp/**/*.py', 'experiments/*.py', 'instances/hg/*.txt', 'LICENSE.md'):
        files += [(f, 'dynamic-dispatch-waves/' + f.relative_to(ddw).as_posix()) for f in sorted(ddw.glob(pattern))]
    files += [(f, 'tmp/ws_deps/' + f.relative_to(deps).as_posix()) for f in sorted((deps / 'vrplib').rglob('*.py'))]
    files += [(f, 'tmp/ws_deps/' + f.relative_to(deps).as_posix()) for f in sorted(deps.glob('vrplib-*/LICENSE*'))]
    stubs = HERE / 'kaggle_stubs'
    files += [(f, 'tmp/ws_deps/' + f.relative_to(stubs).as_posix()) for f in sorted(stubs.rglob('*.py'))]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, name in files:
            z.write(path, name)
    return buf.getvalue(), [name for _, name in files]


def finished(folder):
    """Ids of the jobs whose result file is in `folder` (the layout of batch.py --out)."""
    return {j['id'] for j in batch.job_list(Path(folder).resolve(), list(batch.SEEDS)) if Path(j['done']).exists()}


def plan(n_cpu, n_gpu, excluded, waves=(7, 8), tag='', only='', cap=10.0, gpu_cap=9.0, gpu_only=''):
    """Jobs in the order of batch.py (seed after seed) go to the least loaded worker with room for them.

    GPU kernels take the flat DQN jobs that have a time for a shared T4, those starting with --gpu-only; CPU kernels
    take what is left.  Jobs without room are left for the next round.  Returns the kernels and the ids left over.
    """
    jobs = [j for j in batch.job_list(Path('x'), list(batch.SEEDS)) if j['wave'] in waves and j['id'] not in excluded
            and j.get('kaggle', True) and j['id'].startswith(tuple(only.split(',')))]
    kernels, left = [], jobs
    for kind, count, hours in (('g', n_gpu, gpu_cap), ('c', n_cpu, cap)):
        bins = [dict(slug=f'{PREFIX}-{tag}{kind}{i + 1}', gpu=kind == 'g', load=[0.0] * WORKERS, jobs=[]) for i in range(count)]
        rest = []
        for j in left:
            minutes = j.get('gpu') if kind == 'g' else j['minutes']
            slot = min(((b['load'][w], i, w) for i, b in enumerate(bins) for w in range(WORKERS)), default=None)
            if slot is None or not minutes or (kind == 'g' and not j['id'].startswith(tuple(gpu_only.split(',')))) \
                    or slot[0] + minutes > hours * 60:
                rest.append(j)
                continue
            b = bins[slot[1]]
            b['load'][slot[2]] += minutes
            b['jobs'].append((minutes, j['id']))
        for b in bins:                                     # longest first: no long job starts late
            b['ids'] = [i for _, i in sorted(b.pop('jobs'), key=lambda x: -x[0])]
            b['weight'] = sum(b.pop('load'))
        kernels, left = kernels + [b for b in bins if b['ids']], rest
    return kernels, [j['id'] for j in left]


def excluded_ids(paths):
    """Job ids of state files; a file may also be a plain JSON list of ids (jobs run elsewhere)."""
    ids = set()
    for p in filter(None, paths.split(',')):
        for k in json.loads(Path(p).read_text()):
            ids.update([k] if isinstance(k, str) else k.get('ids', []))
    return ids


def waves_of(a):
    return tuple(int(w) for w in a.waves.split(','))


def cmd_payload(a):
    blob, names = bundle()
    print(f'{len(names)} files, zip {len(blob) / 1024:.0f} KiB, base64 {len(base64.b64encode(blob)) / 1024:.0f} KiB')
    if a.to:
        zipfile.ZipFile(io.BytesIO(blob)).extractall(a.to)
        print('unpacked to', a.to)


def the_plan(a):
    done = finished(a.results) if a.results else set()
    kernels, left = plan(a.cpu, a.gpu, excluded_ids(a.exclude) | done, waves_of(a), a.tag, a.only, a.cap_hours, a.gpu_cap_hours, a.gpu_only)
    if a.ids:                                             # exactly these jobs, one kernel
        kernels, left = [dict(slug=f'{PREFIX}-{a.tag}{"g" if a.gpu else "c"}1', gpu=bool(a.gpu), ids=a.ids.split(','), weight=0.0)], []
    return kernels, left


def cmd_plan(a):
    kernels, left = the_plan(a)
    for k in kernels:
        print(f'{k["slug"]}: {len(k["ids"])} jobs, about {k["weight"] / WORKERS / 60:.1f} h with {WORKERS} at a time')
        if a.verbose:
            print('   ' + ' '.join(k['ids']))
    print(f'{len(left)} jobs left for a later round')


def cmd_push(a):
    toks = kr.tokens(a.tokens)
    kernels, left = the_plan(a)
    print(f'{len(kernels)} kernels, {len(left)} jobs left for a later round')
    accounts = dict(c=[int(x) for x in a.cpu_accounts.split(',') if x], g=[int(x) for x in a.gpu_accounts.split(',') if x])
    turn = dict(c=0, g=0)
    blob = base64.b64encode(bundle()[0]).decode()
    state_path = Path(a.state)
    state = json.loads(state_path.read_text()) if state_path.exists() else []
    for k in kernels:
        kind = 'g' if k['gpu'] else 'c'
        if a.skip_pushed and any(s['ref'].endswith('/' + k['slug']) for s in state):
            print(f'{k["slug"]}: already in the state file -> not pushed again')
            continue
        if not accounts[kind] or not k['ids']:
            print(f'{k["slug"]}: no account given or no job -> not pushed')
            continue
        for _ in range(len(accounts[kind])):              # next account of this kind that is not busy with other work
            acc = accounts[kind][turn[kind] % len(accounts[kind])]
            turn[kind] += 1
            api, user = kr.api_for(toks[acc - 1])
            others = [r for r in kr.account_kernels(api) if r[1] in kr.BUSY and f'/{PREFIX}' not in r[0]]
            if not others:
                break
            print(f'acc{acc}: busy with other work -> skipped for {k["slug"]}')
        else:
            print(f'{k["slug"]}: every account of its kind is busy -> not pushed')
            continue
        args = ['--workers', str(WORKERS), '--stop-after-hours', str(a.stop_after_hours), '--limit-hours', '11.4',
                '--device', 'auto' if k['gpu'] else 'cpu']
        folder = Path(tempfile.mkdtemp(prefix='kgpush'))
        (folder / 'main.py').write_text(KERNEL % dict(args=args, ids=k['ids'], payload=blob), encoding='utf-8')
        (folder / 'kernel-metadata.json').write_text(json.dumps(dict(
            id=f'{user}/{k["slug"]}', title=k['slug'], code_file='main.py', language='python',
            kernel_type='script', is_private=True, enable_gpu=k['gpu'], enable_tpu=False, enable_internet=False,
            dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])))
        try:
            r = api.kernels_push(str(folder))
        except Exception as e:  # noqa  (one refusal must not lose the record of the others)
            print(f'acc{acc}: {k["slug"]} refused: {type(e).__name__} {str(e)[:200]}')
            continue
        print(f'acc{acc}: pushed {k["slug"]} ({len(k["ids"])} jobs, {"GPU" if k["gpu"] else "CPU"}) '
              f'version {r.version_number} error={r.error!r}')
        if not r.error:
            state = [s for s in state if s['ref'] != f'{user}/{k["slug"]}']
            state.append(dict(account=acc, ref=f'{user}/{k["slug"]}', version=r.version_number, gpu=k['gpu'], ids=k['ids']))
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=1))
    print('state ->', state_path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['status', 'payload', 'plan', 'push', 'watch', 'logs'])
    ap.add_argument('--tokens')
    ap.add_argument('--cpu-accounts', default='')
    ap.add_argument('--gpu-accounts', default='')
    ap.add_argument('--cpu', type=int, default=0, help='number of CPU kernels')
    ap.add_argument('--gpu', type=int, default=0, help='number of GPU kernels')
    ap.add_argument('--exclude', default='', help='state files whose jobs are left out, comma-separated')
    ap.add_argument('--ids', default='', help='push exactly these jobs as one kernel (a GPU kernel with --gpu 1)')
    ap.add_argument('--results', default='', help='folder of collected results: finished jobs are left out')
    ap.add_argument('--cap-hours', type=float, default=10.0, help='planned length of a CPU kernel')
    ap.add_argument('--gpu-cap-hours', type=float, default=9.0)
    ap.add_argument('--gpu-only', default='flat2k4_', help='prefixes of the jobs that may use a GPU kernel')
    ap.add_argument('--stop-after-hours', type=float, default=10.5)
    ap.add_argument('--waves', default='7,8', help='waves of batch.py to plan, comma-separated')
    ap.add_argument('--only', default='', help='comma-separated prefixes of job ids to plan')
    ap.add_argument('--skip-pushed', action='store_true', help='leave out kernels that the state file already lists')
    ap.add_argument('--tag', default='', help='put into the kernel names, so that a new round does not replace an old one')
    ap.add_argument('--state', default=str(WORKTREE / 'experiments/runs_long/kaggle/state.json'))
    ap.add_argument('--dest', default=str(WORKTREE / 'experiments/runs_long/kaggle'))
    ap.add_argument('--to', default='')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--max-hours', type=float, default=13)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--tail', type=int, default=40)
    a = ap.parse_args()
    {'status': kr.cmd_status, 'watch': kr.cmd_watch, 'logs': kr.cmd_logs, 'payload': cmd_payload, 'plan': cmd_plan,
     'push': cmd_push}[a.cmd](a)
