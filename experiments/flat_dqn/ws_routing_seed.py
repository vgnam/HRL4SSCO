#!/usr/bin/env python
"""Train and test WS-option on DSIRP or DDWP for another seed, with experiments/ws_routing/run.py
unchanged, but writing the results under a folder of our own instead of the checkout that holds it.

    python ws_routing_seed.py <checkout root> dsirp|ddwp <seed> <output root> [setting] [episodes per epoch]

A setting of routing_configs.py other than the first replaces the task module that run.py imports;
the training loop and the agent stay those of experiments/ws_routing.  run.py trains for 20 epochs of 10
episodes; another number of episodes per epoch replaces the two constants in its source.

Results land in <output root>/experiments/runs/ws_routing_<seed>/<task>/, the layout run.py uses.
"""
import importlib.util
import sys
from pathlib import Path

root, task, seed, out = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], Path(sys.argv[4]).resolve()
source = root / 'experiments' / 'ws_routing'
sys.path.insert(0, str(source))
if len(sys.argv) > 5 and sys.argv[5]:
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    from routing_configs import load
    sys.modules['inventory_task' if task == 'dsirp' else 'wave_task'] = load(root, task, sys.argv[5])
spec = importlib.util.spec_from_file_location('ws_routing_run', source / 'run.py')
module = importlib.util.module_from_spec(spec)
if len(sys.argv) > 6:
    per_epoch, code = int(sys.argv[6]), (source / 'run.py').read_text(encoding='utf-8')
    for old, new in (('task.training(rng, 200)', f'task.training(rng, {20 * per_epoch})'), ('for _ in range(10)', f'for _ in range({per_epoch})')):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    exec(compile(code, str(source / 'run.py'), 'exec'), module.__dict__)
else:
    spec.loader.exec_module(module)
module.ROOT = out                  # run.py uses ROOT only to place its output folder; the tasks keep their own
sys.argv = ['run.py', task, '--seed', seed]
module.main()
