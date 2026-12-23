#!/usr/bin/env python
"""Train and test WS-option on DSIRP or DDWP for another seed, with experiments/ws_routing/run.py
unchanged, but writing the results under a folder of our own instead of the checkout that holds it.

    python ws_routing_seed.py <checkout root> dsirp|ddwp <seed> <output root> [setting]

A setting of routing_configs.py other than the first replaces the task module that run.py imports;
the training loop and the agent stay those of experiments/ws_routing.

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
spec.loader.exec_module(module)
module.ROOT = out                  # run.py uses ROOT only to place its output folder; the tasks keep their own
sys.argv = ['run.py', task, '--seed', seed]
module.main()
