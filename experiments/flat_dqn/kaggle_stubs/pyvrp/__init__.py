"""Stand-in for pyvrp 0.6 on machines where it cannot be installed (no wheel for the Python of Kaggle).

The DDWP environment only stores VehicleType objects.  No solver of pyvrp is called by the code that is run
with this stand-in: routes are built by experiments/ws_routing/wave_task.py.  Every other name is a
placeholder that raises as soon as it is used, so nothing can silently run on a fake solver.
"""


class VehicleType:
    def __init__(self, capacity, num_available, fixed_cost=0, tw_early=None, tw_late=None):
        self.capacity, self.num_available, self.fixed_cost = capacity, num_available, fixed_cost
        self.tw_early, self.tw_late = tw_early, tw_late

    def __repr__(self):
        return f'VehicleType(capacity={self.capacity}, num_available={self.num_available}, fixed_cost={self.fixed_cost})'


class Missing:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(f'pyvrp.{type(self).__name__} is not available: this is a stand-in with VehicleType only')


def placeholder(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return type(name, (Missing,), {})


__getattr__ = placeholder
