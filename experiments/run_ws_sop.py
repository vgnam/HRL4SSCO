"""Run WS-option on Stochastic Orienteering (the RPP environment from main).
Preserve the training loop and beam decoder. Log the reference single-map test
and a separate held-out bank of 100 independently generated maps.
"""
import argparse
import contextlib
import csv
import json
import os
import random
import sys
import types
from time import perf_counter
from prepare_ws_tasks import ROOT, SRC, REV

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path[:0] = [str(ROOT/'RPP'), str(SRC/'RPP')]
import numpy as np
import torch
# Agent imports TensorBoard eagerly. Only the metrics writer is needed here.
tb = types.ModuleType('torch.utils.tensorboard')
tb.SummaryWriter = None
sys.modules[tb.__name__] = tb
import Agent as rpp
from Env import Env

torch.set_num_threads(1)
MAIN = 'd6790c4db0bcc475e74aec267c152d0253959fc6'


class ObservedEnv(Env):
    """Audit only. The unmodified RPP dynamics are used even on empty days."""
    def __init__(self,*args,**kwargs):
        self.counts = {'steps':0, 'empty':0, 'unavailable_picks':0}
        super().__init__(*args,**kwargs)

    def step(self,action):
        self.counts['steps'] += 1
        self.counts['empty'] += int(not action)
        self.counts['unavailable_picks'] += int(np.sum(self.profit[action] <= 0))
        return super().step(action)


class CalendarEnv(ObservedEnv):
    """Sensitivity run. Even an idle day advances time and evolves remaining profits."""
    def step(self, action):
        if action:
            assert all(self.profit[i] > 0 for i in action)
            return super().step(action)
        self.counts['steps'] += 1
        self.counts['empty'] += 1
        active = self.get_not_visited()
        self.profit[active] = np.maximum(
            self.profit[active] + self.profit_factor*np.random.uniform(-1,1,len(active)),
            self.profit_min)
        distance = 0.
        if self.t == self.T:
            distance = self.dist[self.current_node,self.start_node]/np.max(self.dist)
        self.t += 1
        penalty = self.distance_penalty * max(0.,distance-self.max_daily_distance)
        return self.get_state(), -penalty, self.t > self.T


class FeasibleWS(rpp.Agent):
    """Keep the WS policy, but exclude the depot and visited cities during exploration."""
    def get_action(self,state,context,budget,epsilon=0):
        if not budget or not epsilon:
            return super().get_action(state,context,budget,epsilon)
        stream = np.random.get_state()
        if np.random.rand() < epsilon:
            return list(np.random.choice(np.flatnonzero(state[:,2]>0),budget,replace=False))
        # The original policy consumes the same epsilon coin on the greedy path.
        np.random.set_state(stream)
        return super().get_action(state,context,budget,epsilon)


def train(model,out):
    class JsonWriter:
        def __init__(self,**kw):
            self.f = (out/'metrics.jsonl').open('w')
        def add_scalar(self,key,value,epoch):
            assert np.isfinite(value)
            self.f.write(json.dumps(dict(epoch=epoch,metric=key,value=float(value)))+'\n')
            self.f.flush()
        def close(self):
            self.f.close()
    rpp.SummaryWriter = JsonWriter
    with (out/'training.log').open('w') as log,contextlib.redirect_stdout(log):
        model.train_model(num_epochs=20,num_iterations=10)
    assert model.learning_step == [200,200]
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    (out/'train_audit.json').write_text(json.dumps(model.env.counts,indent=2))
    # Store the author's random test map, profits, and stream immediately after training.
    model.set_loc(np.random.rand(100,2)*100)
    _,keys,pos,has,cache = np.random.get_state()
    np.savez(out/'reference.npz',loc=model.env.loc,profit=model.env.initial_profit,
             keys=keys,pos=pos,has=has,cache=cache)
    torch.save(model.state_dict(),out/'pending.pt')
    (out/'pending.pt').replace(out/'ws.pt')


def replay(model,actions,rewards,stream):
    env = model.env
    copy = type(env)(env.loc,env.initial_profit,budget=20,T=10)
    after = np.random.get_state()
    np.random.set_state(stream)
    try:
        replayed = []
        for t,action in enumerate(actions):
            assert len(set(action)) == len(action) and all(copy.profit[i]>0 for i in action)
            # get_option consumes a uniform even at zero epsilon before each
            # non-terminal budget choice. The profit updates use this same stream.
            if copy.remaining_budget and t+1 < copy.T:
                np.random.rand()
            replayed.append(copy.step(action)[1])
        assert np.allclose(replayed,rewards) and copy.remaining_budget == 0
        if isinstance(copy, CalendarEnv):
            assert copy.t==copy.T+1 and env.t==env.T+1
        end = np.random.get_state()
        assert np.array_equal(end[1],after[1]) and end[2:] == after[2:]
    finally:
        np.random.set_state(after)


@torch.no_grad()
def evaluate(model,out,seed,bank):
    model.eval()
    model.discount = 1.
    if bank == 'reference':
        with np.load(out/'reference.npz') as z:
            model.set_loc(z['loc'])
            model.env.initial_profit = z['profit'].copy()
            np.random.set_state(('MT19937', z['keys'], int(z['pos']), int(z['has']), float(z['cache'])))
    totals, plans = [], []
    elapsed = perf_counter()
    with (out/f'{bank}.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode','map_seed','return','spent','env_days_advanced','actions','daily_rewards'])
        for i in range(100):
            map_seed = None
            if bank == 'independent':
                map_seed = 760000 + i
                np.random.seed(map_seed)
                model.set_loc(np.random.rand(100,2)*100)
            stream = np.random.get_state()
            _,_,_,actions,rewards,_,total = model.run_episode(beam_search=True)
            actions = [list(map(int,a)) for a in actions]
            plan = list(map(len,actions))
            assert len(actions)==10 and sum(plan)==20 and np.isclose(total,sum(rewards))
            replay(model,actions,rewards,stream)
            totals.append(total)
            plans.append(plan)
            w.writerow([i,map_seed,total,sum(plan),model.env.t-1,json.dumps(actions),json.dumps(rewards)])
            if (i+1)%20 == 0:
                f.flush()
                print(bank,i+1,'episodes',round(perf_counter()-elapsed,2),'seconds',flush=True)
    stats = dict(task='SOP',bank=bank,seed=seed,policy='WS-option',agent_source=MAIN,
                 calendar_fix=isinstance(model.env,CalendarEnv),
                 encoder_source=REV,n=100,T=10,K=20,epochs=20,iterations=10,beam=10,
                 episodes=len(totals),maps=1 if bank=='reference' else len(totals),
                 mean_return=np.mean(totals),sd=np.std(totals,ddof=1),mean_spent=20,
                 episodes_with_empty_days=int((np.min(plans,axis=1)==0).sum()),
                 mean_daily=np.mean(plans,axis=0).tolist())
    (out/f'{bank}.json').write_text(json.dumps(stats,indent=2))
    print('DONE',stats,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--eval-only',action='store_true')
    parser.add_argument('--calendar',action='store_true',help='Correct idle days and exploration masks')
    args=parser.parse_args()
    out = ROOT/'experiments'/'runs'/f'ws_tasks_{args.seed}'/('sop_calendar' if args.calendar else 'sop')
    out.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print('SOP WS-option CPU',args.seed,torch.__version__,flush=True)
    policy,environment = (FeasibleWS,CalendarEnv) if args.calendar else (rpp.Agent,ObservedEnv)
    model = policy(environment(np.random.rand(100,2)*100,budget=20,T=10))
    if not args.eval_only:
        if (out/'ws.pt').exists():
            raise FileExistsError('Checkpoint exists. Use --eval-only or a different seed.')
        train(model,out)
        print('Training complete',model.env.counts,flush=True)
    model.load_state_dict(torch.load(out/'ws.pt',map_location='cpu',weights_only=True))
    for bank in ('reference','independent'):
        evaluate(model,out,args.seed,bank)


if __name__ == '__main__':
    main()
