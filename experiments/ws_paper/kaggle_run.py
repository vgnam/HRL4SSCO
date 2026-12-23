#!/usr/bin/env python
"""Push ws_paper.py to Kaggle as private CPU-only script kernels and collect the results.

Needs the `kaggle` package >= 2.0 (KGAT_ access tokens).  The token file holds one
token per line; accounts are addressed by line number.  Tokens are never printed
and never written anywhere.

  status  --tokens F                         what every account is running, GPU quota
  plan    --kernels 4                        how the 70 jobs are split
  push    --tokens F --accounts 2,9 --kernels 4 [--smoke]
  watch   --tokens F --state state.json --dest DIR
  logs    --tokens F --state state.json
"""
import argparse
import base64
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
PREFIX = 'ws-option-paper'
SEEDS = '42,43,44,45,46'
BUSY = ('RUNNING', 'QUEUED', 'NEW_SCRIPT', 'CANCEL_REQUESTED')
DONE = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')

KERNEL = '''# WS-option paper re-run (CPU only): unpack the authors' code and the driver, run a job list.
import base64, io, os, shutil, subprocess, sys, zipfile
ARGS = %(args)r
PAYLOAD = """%(payload)s"""
src, out = '/tmp/ws_src', '/tmp/ws_out'
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(src)
work = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.getcwd()
print('cpu_count', os.cpu_count(), flush=True)
rc = subprocess.call([sys.executable, '-u', src + '/experiments/ws_paper/ws_paper.py', '--src', src,
                      '--out', out, '--archive', work + '/results.zip'] + ARGS)
if os.path.exists(out + '/summary.json'):
    shutil.copy(out + '/summary.json', work + '/summary.json')
print('driver exit code', rc, flush=True)
'''


def tokens(path):
    return [line.strip() for line in open(path) if line.strip()]


def api_for(token):
    os.environ['KAGGLE_API_TOKEN'] = token
    os.environ.pop('KAGGLE_USERNAME', None)
    os.environ.pop('KAGGLE_KEY', None)
    os.environ['KAGGLE_CONFIG_DIR'] = tempfile.mkdtemp(prefix='kgcfg')
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api, api.config_values.get('username')


def status_name(resp):
    return str(getattr(resp, 'status', resp)).split('.')[-1]


def account_kernels(api, n=12):
    rows = []
    for k in api.kernels_list(mine=True, page_size=n, sort_by='dateRun') or []:
        try:
            st = status_name(api.kernels_status(k.ref))
        except Exception as e:  # noqa
            st = 'UNKNOWN ' + type(e).__name__
        rows.append((k.ref, st, str(getattr(k, 'last_run_time', ''))[:19]))
    return rows


def payload():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ('IM', 'RPP'):
            for f in sorted((ROOT / folder).glob('*.py')):
                z.write(f, f'{folder}/{f.name}')
        z.write(HERE / 'ws_paper.py', 'experiments/ws_paper/ws_paper.py')
    return base64.b64encode(buf.getvalue()).decode()


def plan(kernels):
    from ws_paper import job_list
    jobs = job_list('aim+gen+rpp', [int(s) for s in SEEDS.split(',')], 100, 100, 20, 10)
    bins = [dict(cost=0, jobs=[]) for _ in range(kernels)]
    for j in sorted(jobs, key=lambda j: -j['cost']):
        b = min(bins, key=lambda b: b['cost'])
        b['jobs'].append(j['id'])
        b['cost'] += j['cost']
    return bins


def cmd_status(a):
    for i, tok in enumerate(tokens(a.tokens), 1):
        api, user = api_for(tok)
        try:
            g = api.quota_view().gpu_quota
            quota = 'GPU %.1f/%.0fh' % (g.time_used.total_seconds() / 3600, g.total_time_allowed.total_seconds() / 3600)
        except Exception as e:  # noqa
            quota = 'quota ? ' + type(e).__name__
        rows = account_kernels(api)
        busy = [r for r in rows if r[1] in BUSY]
        print('acc%d  %-18s %-14s %s' % (i, user, quota, 'BUSY' if busy else 'idle'))
        for ref, st, when in busy:
            print('        %-10s %s  %s' % (st, when, ref))


def cmd_plan(a):
    for i, b in enumerate(plan(a.kernels), 1):
        print(f'kernel {i}: {len(b["jobs"])} jobs, ~{b["cost"] / 3600:.1f} laptop-core-hours')
        print('   ' + ' '.join(b['jobs']))


def cmd_push(a):
    toks = tokens(a.tokens)
    accounts = [int(x) for x in a.accounts.split(',')]
    if a.smoke:
        specs = [dict(slug=f'{PREFIX}-smoke', args=['--smoke', '--seeds', '42', '--epochs', '2', '--iters', '2',
                                                    '--n-test', '3', '--n-test-large', '2'])
                 for _ in accounts]
    else:
        specs = [dict(slug=f'{PREFIX}-{i}', args=['--seeds', SEEDS, '--only', ','.join(b['jobs'])])
                 for i, b in enumerate(plan(a.kernels), 1)]
    body = payload()
    state = []
    for k, spec in enumerate(specs):
        acc = accounts[k % len(accounts)]
        api, user = api_for(toks[acc - 1])
        others = [r for r in account_kernels(api) if r[1] in BUSY and f'/{PREFIX}' not in r[0]]
        if others:
            print(f'acc{acc} {user}: busy with {others[0][0]} -> not pushing {spec["slug"]}')
            continue
        folder = Path(tempfile.mkdtemp(prefix='kgpush'))
        (folder / 'main.py').write_text(KERNEL % dict(args=spec['args'], payload=body), encoding='utf-8')
        (folder / 'kernel-metadata.json').write_text(json.dumps(dict(
            id=f'{user}/{spec["slug"]}', title=spec['slug'], code_file='main.py', language='python',
            kernel_type='script', is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
            dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])))
        r = api.kernels_push(str(folder))
        print(f'acc{acc} {user}: pushed {spec["slug"]} version {r.version_number} error={r.error!r} {r.url}')
        if not r.error:
            state.append(dict(account=acc, ref=f'{user}/{spec["slug"]}', version=r.version_number))
    Path(a.state).write_text(json.dumps(state, indent=1))
    print('state ->', a.state)


def cmd_watch(a):
    toks, state = tokens(a.tokens), json.loads(Path(a.state).read_text())
    dest, t0, last, fetched = Path(a.dest), time.time(), {}, set()
    while True:
        for k in state:
            if k['ref'] in fetched:
                continue
            try:
                api, _ = api_for(toks[k['account'] - 1])
                st = status_name(api.kernels_status(k['ref']))
                if st != last.get(k['ref']):
                    print(f'[{(time.time() - t0) / 60:6.0f} min] {k["ref"]}: {st}', flush=True)
                    last[k['ref']] = st
                if st in DONE:
                    target = dest / k['ref'].replace('/', '__')
                    target.mkdir(parents=True, exist_ok=True)
                    files, _ = api.kernels_output(k['ref'], str(target), force=True, quiet=True)
                    print('   downloaded', len(files), 'files to', target, flush=True)
                    fetched.add(k['ref'])
            except Exception as e:  # noqa  (network hiccups must not kill the watcher)
                print('   ', k['ref'], type(e).__name__, str(e)[:200], flush=True)
        if len(fetched) == len(state) or time.time() - t0 > a.max_hours * 3600 or a.once:
            break
        time.sleep(a.interval)
    print('finished:', len(fetched), 'of', len(state), 'kernels collected', flush=True)


def cmd_logs(a):
    toks = tokens(a.tokens)
    for k in json.loads(Path(a.state).read_text()):
        api, _ = api_for(toks[k['account'] - 1])
        print('=====', k['ref'], status_name(api.kernels_status(k['ref'])))
        try:
            log = api.kernels_logs(k['ref'])
        except Exception as e:  # noqa
            log = type(e).__name__ + ' ' + str(e)[:200]
        try:
            lines = [d.get('data', '').rstrip('\n') for d in json.loads(log)]
        except Exception:  # noqa
            lines = log.splitlines()
        print('\n'.join(lines[-a.tail:]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['status', 'plan', 'push', 'watch', 'logs'])
    ap.add_argument('--tokens')
    ap.add_argument('--accounts', default='')
    ap.add_argument('--kernels', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--state', default='kaggle_state.json')
    ap.add_argument('--dest', default='kaggle_out')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--max-hours', type=float, default=13)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--tail', type=int, default=40)
    a = ap.parse_args()
    globals()['cmd_' + a.cmd](a)
