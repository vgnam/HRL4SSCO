"""Training and paired held-out evaluation for WS-option only, DSR-C, Q and A."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter
from prepare_ws_tasks import ROOT, SRC, REV

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--variants', nargs='+', choices=['C','Q','A'], default=['C','Q','A'])
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--device', default='cpu', choices=['cuda','cpu'])
parser.add_argument('--eval-only', action='store_true')
args = parser.parse_args()
os.environ['DSR_DEVICE'] = args.device
sys.path.insert(0, str(SRC/'DSR'))
import torch
import numpy as np
from Agent import Agent
from Env import Env
from lexlaw.envs.dsr import Episode

torch.set_num_threads(2)


def run(variant):
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = ROOT/'experiments'/'runs'/f'ws_tasks_{seed}'/f'dsr_{variant}'
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out/'ws.pt'
    shock = (7,.15) if variant == 'A' else None
    env = Env(30,variant,budget=20,cap=4,T=15,aftershock=shock)
    model = Agent(env)
    start = perf_counter()
    print('DSR', variant, 'WS-option', seed, args.device, torch.__version__, flush=True)
    if not args.eval_only:
        if ckpt.exists():
            raise FileExistsError(f'{ckpt} exists, use --eval-only to evaluate it')
        with (out/'training.log').open('w',encoding='utf-8') as f:
            def log(line):
                line = f'{perf_counter()-start:.1f}s {line}'
                print(line, file=f, flush=True)
                print(variant, line, flush=True)
            history = model.train_model(list(range(30,100)),20,10,np.random.default_rng(seed),log)
        assert np.isfinite(history).all() and model.learning_step == [3000,3000]
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        torch.save(model.state_dict(),out/'pending.pt')
        (out/'pending.pt').replace(ckpt)
    model.load_state_dict(torch.load(ckpt,map_location=args.device,weights_only=True))
    model.eval()
    scores, spent, plans = [], [], []
    with (out/'episodes.csv').open('w',newline='') as f, torch.no_grad():
        w = csv.writer(f)
        w.writerow(['network','seed','return','spent','actions','daily_rewards'])
        for g in range(12):
            model.set_network(g)
            for j in range(8):
                test_seed = 7919*g + 13*j
                _,_,actions,rewards,_,total = model.run_episode(test_seed)
                replay = Episode(env.net,test_seed,20,4,T=15,aftershock=shock)
                daily = [replay.step(day) for day in actions]
                assert replay.done and np.isclose(replay.total,total)
                assert np.allclose(np.array(rewards)*env.net.w.sum(),daily)
                schedule = list(map(len,actions))
                assert sum(schedule) <= 20 and max(schedule) <= 4 and len(actions)==15
                scores.append(total)
                spent.append(sum(schedule))
                plans.append(schedule)
                w.writerow([g,test_seed,total,spent[-1],json.dumps(actions),json.dumps(daily)])
            f.flush()
    summary = dict(task='DSR-'+variant,policy='WS-option',seed=seed,source=REV,
                   n=300,T=15,K=20,cap=4,aftershock=shock,epochs=20,iterations=10,
                   train_networks=[30,99],test_networks=12,episodes=len(scores),
                   mean_return=np.mean(scores),sd=np.std(scores,ddof=1),
                   mean_spent=np.mean(spent),mean_daily=np.mean(plans,0).tolist())
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('DONE',variant,summary,flush=True)


if __name__=='__main__':
    for variant in args.variants:
        run(variant)
