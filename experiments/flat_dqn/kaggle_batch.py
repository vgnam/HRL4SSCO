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

What goes where: the flat DQN of AIM, RPP and DDWP runs on GPU kernels (measured about 3 times
faster than on a CPU); WS-option and the rules run on CPU kernels (measured slower on a GPU).  An
account that is running anything else is never used.

DSIRP stays on the local machine: its 30 instances are 80 MB of JSON, too much for a script kernel,
and its jobs are the cheap ones (python batch.py --wave 2 --only ws_dsirp,flat_dsirp).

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

PREFIX = 'baseline-batch'
GPU_JOBS = ('flat_aim', 'flat_rpp', 'flat_ddwp')
GPU_SPEEDUP = 3.0                 # measured on a laptop GPU; only used to balance the kernels
SMOKE_CPU = ['ws_ddwp_s42', 'rules_ddwp', 'rules_ddwp_TW8', 'rules_ddwp_DL2', 'rules_ddwp_TW2u', 'rpp_ws_T20_K10_s47']
SMOKE_GPU = ['flat_ddwp_s47', 'flat_ddwp_TW8_s42', 'flat_aim_T10_K10_s47', 'flat_rpp_T10_K10_s47']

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


def is_gpu(job_id):
    return job_id.startswith(GPU_JOBS)


def weight(job):                                          # rough kernel minutes with 4 jobs at a time
    return job['minutes'] / GPU_SPEEDUP if is_gpu(job['id']) else job['minutes'] * 1.3


def plan(n_cpu, n_gpu, excluded, waves=(2, 3), tag='', only=''):
    jobs = [j for j in batch.job_list(Path('x'), list(batch.SEEDS)) if j['wave'] in waves
            and j['id'] not in excluded and not j['id'].startswith('rules_') and j.get('kaggle', 'dsirp' not in j['id'])
            and j['id'].startswith(tuple(only.split(',')))]    # '' is a prefix of every id
    kernels = []
    for kind, count, pick in (('c', n_cpu, lambda j: not is_gpu(j['id'])), ('g', n_gpu, lambda j: is_gpu(j['id']))):
        bins = [dict(slug=f'{PREFIX}-{tag}{kind}{i + 1}', gpu=kind == 'g', ids=[], weight=0.0) for i in range(count)]
        for job in sorted(filter(pick, jobs), key=lambda j: -weight(j)):   # longest first, into the lightest kernel
            if not bins:
                raise SystemExit(f'no {kind} kernel for {job["id"]}')
            b = min(bins, key=lambda b: b['weight'])
            b['ids'].append(job['id'])
            b['weight'] += weight(job)
        kernels += bins
    return kernels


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


def cmd_plan(a):
    for k in plan(a.cpu, a.gpu, excluded_ids(a.exclude), waves_of(a), a.tag, a.only):
        print(f'{k["slug"]}: {len(k["ids"])} jobs, about {k["weight"] / 4 / 60:.1f} h with 4 at a time')
        if a.verbose:
            print('   ' + ' '.join(k['ids']))


def cmd_push(a):
    toks = kr.tokens(a.tokens)
    if a.smoke:
        kernels = [dict(slug=f'{PREFIX}-smoke-c', gpu=False, ids=SMOKE_CPU),
                   dict(slug=f'{PREFIX}-smoke-g', gpu=True, ids=SMOKE_GPU)]
    else:
        kernels = plan(a.cpu, a.gpu, excluded_ids(a.exclude), waves_of(a), a.tag, a.only)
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
        args = ['--workers', '4', '--stop-after-hours', str(a.stop_after_hours), '--device', 'auto' if k['gpu'] else 'cpu']
        if a.smoke:
            args += ['--echo', '6']
        folder = Path(tempfile.mkdtemp(prefix='kgpush'))
        (folder / 'main.py').write_text(KERNEL % dict(args=args, ids=k['ids'], payload=blob), encoding='utf-8')
        (folder / 'kernel-metadata.json').write_text(json.dumps(dict(
            id=f'{user}/{k["slug"]}', title=k['slug'], code_file='main.py', language='python',
            kernel_type='script', is_private=True, enable_gpu=k['gpu'], enable_tpu=False, enable_internet=False,
            dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])))
        r = api.kernels_push(str(folder))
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
    ap.add_argument('--cpu', type=int, default=6, help='number of CPU kernels')
    ap.add_argument('--gpu', type=int, default=3, help='number of GPU kernels')
    ap.add_argument('--exclude', default='', help='state files whose jobs are left out, comma-separated')
    ap.add_argument('--smoke', action='store_true', help='two small kernels that exercise every kind of job')
    ap.add_argument('--stop-after-hours', type=float, default=10.5)
    ap.add_argument('--waves', default='2,3', help='waves of batch.py to plan, comma-separated')
    ap.add_argument('--only', default='', help='comma-separated prefixes of job ids to plan')
    ap.add_argument('--skip-pushed', action='store_true', help='leave out kernels that the state file already lists')
    ap.add_argument('--tag', default='', help='put into the kernel names, so that a new round does not replace an old one')
    ap.add_argument('--state', default=str(WORKTREE / 'experiments/runs_baselines/kaggle/state.json'))
    ap.add_argument('--dest', default=str(WORKTREE / 'experiments/runs_baselines/kaggle'))
    ap.add_argument('--to', default='')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--max-hours', type=float, default=13)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--tail', type=int, default=40)
    a = ap.parse_args()
    {'status': kr.cmd_status, 'watch': kr.cmd_watch, 'logs': kr.cmd_logs, 'payload': cmd_payload, 'plan': cmd_plan,
     'push': cmd_push}[a.cmd](a)
