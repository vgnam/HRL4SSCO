"""Look inside the per-instance files of a WS-option re-run (read-only).

Prints, for every trained model, the daily budget schedule it used on the
test instances, the schedules of the RPP baselines, and a few paired
comparisons on the AIM test bank that the main report does not show.

    python inspect_runs.py runs/kaggle/*/results.zip > schedules.txt
"""
import ast
import collections
import csv
import io
import re
import sys
import zipfile

sys.stdout.reconfigure(encoding='utf-8')

files = {}
for zp in sys.argv[1:]:
    z = zipfile.ZipFile(zp)
    for n in z.namelist():
        files[n] = z


def rows(name):
    with files[name].open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8')))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def schedule(name):
    r = rows(name)
    B = [ast.literal_eval(x['budgets']) for x in r]
    avg = [mean(b[t] for b in B) for t in range(len(B[0]))]
    pat = collections.Counter(tuple(b) for b in B)
    top, cnt = pat.most_common(1)[0]
    return mean(float(x['reward']) for x in r), avg, len(pat), list(top), cnt


print('# Budget schedules of the trained models')
print('# columns: file, mean reward, mean budget per day, number of distinct schedules over the test instances, most common schedule')
for prefix in ('aim_ws_', 'aim_sleep', 'aim_gen_', 'rpp_ws_'):
    print('\n## ' + prefix)
    for n in sorted(files):
        if n.startswith(prefix) and re.search(r'/WS-option_n\d+\.csv$', n):
            rew, avg, npat, top, cnt = schedule(n)
            print('%-34s rew %7.2f | %s | distinct %3d | x%-3d %s' % (
                n.replace('/WS-option', '').replace('.csv', ''), rew,
                ' '.join('%.1f' % a for a in avg), npat, cnt, top))

print('\n## RPP baselines at n = 100')
for n in sorted(files):
    if n.startswith('rpp_base_n100_') and n.endswith('.csv'):
        rew, avg, npat, top, cnt = schedule(n)
        r = rows(n)
        mx = mean(max(ast.literal_eval(x['budgets'])) for x in r)
        print('%-44s rew %6.2f | %s | mean largest day %.1f' % (
            n.replace('.csv', ''), rew, ' '.join('%.1f' % a for a in avg), mx))


def per_instance(pattern):
    """reward per test instance, averaged over every file matching pattern"""
    acc = collections.defaultdict(list)
    for n in sorted(files):
        if re.fullmatch(pattern, n):
            for x in rows(n):
                acc[x['graph_seed']].append(float(x['reward']))
    return {k: mean(v) for k, v in acc.items()}, sum(1 for n in files if re.fullmatch(pattern, n))


def paired(a, b):
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    m = mean(d)
    sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
    return m, sd / len(d) ** 0.5, len(d)


print('\n# Paired comparisons on the AIM test bank (n = 200), undiscounted')
print('# difference = first minus second, mean over instances ± standard error; trained policies are averaged over seeds first')
for T, K in ((10, 10), (10, 20), (10, 30), (20, 10)):
    print('\n## T=%d, K=%d' % (T, K))
    ws = r'aim_ws_T%d_K%d_s\d+/' % (T, K)
    base = r'aim_base_n200_T%d_K%d/' % (T, K)
    pol = {p: per_instance(ws + p + r'_n200\.csv')[0] for p in
           ('WS-option', 'average-agent', 'normal-agent', 'static-agent', 'agent-score', 'agent-degree')}
    heur = {p: per_instance(base + p + r'_n200\.csv')[0] for p in
            ('average-score', 'normal-score', 'static-score', 'average-degree')}
    comps = [
        ('learned nodes vs score, budget = average', pol['average-agent'], heur['average-score']),
        ('learned nodes vs score, budget = normal', pol['normal-agent'], heur['normal-score']),
        ('learned nodes vs score, budget = static', pol['static-agent'], heur['static-score']),
        ('learned nodes vs score, budget = learned', pol['WS-option'], pol['agent-score']),
        ('learned budget vs average, nodes = learned', pol['WS-option'], pol['average-agent']),
        ('learned budget vs normal, nodes = learned', pol['WS-option'], pol['normal-agent']),
        ('learned budget vs static, nodes = learned', pol['WS-option'], pol['static-agent']),
    ]
    for label, a, b in comps:
        if a and b:
            m, se, k = paired(a, b)
            print('%-46s %+6.2f ± %.2f  (%d instances)' % (label, m, se, k))
