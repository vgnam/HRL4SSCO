"""Verify per-episode WS-only logs and summarize per environment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write(file, rows):
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(seed):
    root=Path(__file__).resolve().parent/'runs'/f'ws_tasks_{seed}'
    summary, allocation, shock = [], [], []
    routes = {}
    for task,bank in [('dsr_C','episodes'),('dsr_Q','episodes'),('dsr_A','episodes'),
                      ('sop','reference'),('sop','independent'),
                      ('sop_calendar','reference'),('sop_calendar','independent')]:
        folder=root/task
        dsr=task.startswith('dsr_')
        stats=json.loads((folder/('summary.json' if dsr else bank+'.json')).read_text())
        assert stats['seed']==seed and stats['policy']=='WS-option'
        assert (folder/'ws.pt').stat().st_size>0
        with (folder/(bank+'.csv')).open(newline='') as f:
            rows=list(csv.DictReader(f))
        groups={}
        scores,plans=[],[]
        assert len(rows)==stats['episodes']==(96 if dsr else 100)
        for i,r in enumerate(rows):
            actions=json.loads(r['actions'])
            rewards=json.loads(r['daily_rewards'])
            assert len(rewards)==len(actions)==stats['T']
            assert all(len(day)==len(set(day)) for day in actions)
            plan=list(map(len,actions))
            assert sum(plan)==int(r['spent'])<=stats['K']
            ret=float(r['return'])
            assert np.isfinite(ret) and np.isclose(ret,sum(rewards))
            if dsr:
                g=i//8
                assert g==int(r['network']) and int(r['seed'])==7919*g+13*(i%8)
                assert max(plan)<=4 and all(0<=n<260 for day in actions for n in day)
                if task=='dsr_A':
                    day=stats['aftershock'][0]
                    shock.append(dict(network=g,seed=r['seed'],before=sum(plan[:day]),
                                      remaining=stats['K']-sum(plan[:day]),after=sum(plan[day:])))
            else:
                g=i if bank=='independent' else 0
                assert int(r['episode'])==i
                if bank=='independent':
                    assert int(r['map_seed'])==760000+i
                path=sum(actions,[])
                assert len(set(path))==len(path)==20 and all(1<=x<=99 for x in path)
                if task=='sop_calendar':
                    assert stats['calendar_fix'] and int(r['env_days_advanced'])==10
                else:
                    assert int(r['env_days_advanced'])==np.count_nonzero(plan)
            scores.append(ret)
            groups.setdefault(g,[]).append(ret)
            plans.append(plan)
        plans=np.array(plans)
        if bank=='independent':
            routes[task]=np.array(scores)
        assert np.isclose(np.mean(scores),stats['mean_return']) and np.allclose(plans.mean(0),stats['mean_daily'])
        # Map-level uncertainty preserves dependence between trajectories on the same instance.
        means=np.array([np.mean(v) for v in groups.values()])
        if len(means)>1:
            rng=np.random.default_rng(71209)
            boot=rng.choice(means,(10000,len(means))).mean(1)
            lo,hi=np.percentile(boot,[2.5,97.5])
        else:
            lo=hi=''
        tag=stats['task'] if dsr else task.upper().replace('_','-')+'-'+bank
        summary.append(dict(task=tag,policy=stats['policy'],train_seed=seed,maps=len(means),
                            episodes=len(scores),mean_return=np.mean(scores),
                            sd=np.std(scores,ddof=1),lo95=lo,hi95=hi,
                            mean_spent=np.mean(plans.sum(1)),mean_active_days=np.mean((plans>0).sum(1))))
        print(tag,len(scores),'mean',round(np.mean(scores),4),'sd',round(np.std(scores,ddof=1),3),
              'schedule',plans.mean(0).round(2))
        for t,counts in enumerate(plans.T):
            allocation.append(dict(task=tag,step=t,mean_budget=counts.mean(),
                                   share_zero=(counts==0).mean(),mean_remaining_after=stats['K']-plans[:,:t+1].sum(1).mean()))
    write(root/'summary.csv',summary)
    write(root/'allocation.csv',allocation)
    write(root/'shock.csv',shock)
    print('DSR-A zero budget at shock:',sum(r['remaining']==0 for r in shock),'of',len(shock))
    diff=routes['sop_calendar']-routes['sop']
    boot=np.random.default_rng(5992).choice(diff,(10000,len(diff))).mean(1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    result=dict(maps=len(diff),difference='calendar minus original',
                mean=np.mean(diff),lo95=lo,hi95=hi,
                improved=int((diff>0).sum()),worse=int((diff<0).sum()))
    (root/'sop_paired.json').write_text(json.dumps(result,indent=2))
    print('SOP paired',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=42)
    main(ap.parse_args().seed)
