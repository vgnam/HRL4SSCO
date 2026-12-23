#!/usr/bin/env python
"""Run a training script on DDWP with the improved routes of good_routes.py, in training and in the test.

    python with_routes.py <steps per request> <script.py> [arguments of the script]

Only the route heuristic of the environment changes; routing_configs.load installs it for every method alike.
"""
import os
import runpy
import sys
from pathlib import Path

os.environ['DDWP_ROUTE_STEPS'] = sys.argv[1]
sys.argv = sys.argv[2:]
sys.path[:0] = [str(Path(sys.argv[0]).resolve().parent), str(Path(__file__).resolve().parent)]
import routing_configs  # noqa: E402
ORIGINAL = routing_configs.load


def load(root, name, config=''):
    module = ORIGINAL(root, name, config)
    if name == 'ddwp':
        import good_routes
        import importlib
        real = sys.modules.get('wave_task') if hasattr(sys.modules.get('wave_task'), 'route') else importlib.import_module('wave_task')
        assert hasattr(real, 'route'), 'the module that holds route() was replaced before the routes were installed'
        good_routes.install(float(os.environ['DDWP_ROUTE_STEPS']))
        print('DDWP routes: improved insertion,', os.environ['DDWP_ROUTE_STEPS'], 'steps per request', flush=True)
    return module


routing_configs.load = load
runpy.run_path(sys.argv[0], run_name='__main__')
