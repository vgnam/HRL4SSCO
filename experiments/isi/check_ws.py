"""The shared-adjacency batches give the training of the original agent: python check_ws.py fast|slow"""
import sys, time
import numpy as np, torch
import problem as P
torch.set_num_threads(1)
WS, feats = P.ws_classes(P.find_root(), sys.argv[1] == 'fast')
p, a, t0 = P.Problem('india', 10, 50), None, time.time()
a = WS(feats, 1)
out = [a.run(P.Episode(p, s), ph) for ph in ('sleep', 'wake') for s in (1, 2, 3)]
print(sys.argv[1], np.round(out, 4).tolist(), f'{time.time() - t0:.0f}s')
