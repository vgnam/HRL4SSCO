#!/usr/bin/env python
"""Finished jobs so far in running kernels:  python live_logs.py <token file> <state.json> [...]   (writes live_times.json next to the first state file)"""
import json
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ws_paper'))
import kaggle_run as kr

toks, times, waits, apis = kr.tokens(sys.argv[1]), {}, [], {}
for state in sys.argv[2:]:
    for k in json.loads(Path(state).read_text()):
        if k['account'] not in apis:
            apis[k['account']] = kr.api_for(toks[k['account'] - 1])[0]
        api, lines = apis[k['account']], []

        def read(api=api, ref=k['ref'], lines=lines):
            try:
                for x in api.kernels_logs_stream(ref):
                    lines.append(str(x))
            except Exception as e:  # noqa
                lines.append(f'stream ended: {type(e).__name__} {str(e)[:100]}')

        t = threading.Thread(target=read, daemon=True)
        t.start()
        waits.append((t, k, lines))
for i, (t, k, lines) in enumerate(waits):
    t.join(25 if i == 0 else 2)
    hits = re.findall(r'\[ *([\d.]+) min\] (\S+) +rc=(\S+) (\w+) +(\d+)s', '\n'.join(lines))
    bad = [h[1] for h in hits if h[3] != 'ok']
    print(f'acc{k["account"]} {k["ref"].split("/")[1]}: {len(hits)}/{len(k["ids"])} done, last at {hits[-1][0] if hits else "-"} min, failed {bad}'
          + ('' if hits else ' | ' + ' '.join(lines)[-160:]))
    times.update({h[1]: int(h[4]) for h in hits if h[3] == 'ok'})
Path(sys.argv[2]).with_name('live_times.json').write_text(json.dumps(times, indent=1))
