"""Replay archived 3.7 goals. Compute effects only after select() has committed."""
import json
from train_direct_ar import out,base,np,torch,seeds,read,write,DirectAR,Graph,State
from eval_intact37 import new_states

def scenarios():
    old={}
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3==0)):
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        for t in range(9):
            A=np.flatnonzero(base.actions[j,t])
            if len(A)==2:old['pilot',int(base.ids[j]),t+1]=(Graph.from_adj(adj),base.X[j,t],A)
    def record(g,t,adj,st,blocked):old['fresh',g,t]=(Graph.from_adj(adj),st,blocked)
    # Recreate the exact 100 supplementary graphs and histories of eval_intact37.
    for _ in new_states(record):pass
    assert len(old)==199
    return old

def key(r):
    return r['group'],int(r['graph']),int(r['day']),r['mask'],r['mode']
def models():
    nets={k:{} for k in ['ar','nolocal']}
    for k in nets:
        for seed in seeds:nets[k][seed]=DirectAR.load(out/f'{k}_{seed}.pt')
    return nets
def evaluate():
    nets=models()
    prior=out.parent/'intact37'
    frozen=read(prior/'queries.csv')
    raw=scenarios()
    print('queries',len(frozen),flush=True)
    rows=[]
    # Verify original choices meet exactly the same labels with independent spread code.
    refs={k:{} for k in ('direct','critic_pool','film_z')}
    for file in ('direct_predictions.csv','predictions.csv'):
        for row in read(prior/file):
            if row['model'] in refs:refs[row['model']][key(row),int(row['seed'])]=row
    for n,item in enumerate(frozen):
        group,graph,day,mask,mode=key(item)
        gr,st,blocked=raw[group,graph,day]
        forbidden=blocked if mask=='ban' else ()
        ctx=State(gr,st)
        gs=[np.array(json.loads(item[x])) for x in ('g_a','g_b')]
        a,b=[tuple(map(int,item[f'anchor_{j}'].split('-'))) for j in 'ab']
        assert (ctx.effect(a)>=gs[0]-1e-9).all() and (ctx.effect(b)>=gs[1]-1e-9).all()
        assert not (ctx.effect(a)>=gs[1]-1e-9).all() and not (ctx.effect(b)>=gs[0]-1e-9).all()
        cache={}
        for kind in ['direct','critic_pool','film_z','ar','nolocal','static','no_residual','no_overlap','rule']:
            for seed in (seeds if kind!='rule' else (0,)):
                if kind in refs:
                    ref=refs[kind][key(item),seed]
                    choices=[tuple(map(int,ref[k].split('-'))) for k in ('chosen_a','chosen_b')]
                else:
                    net=nets['nolocal' if kind=='nolocal' else 'ar'][seed or 41]
                    choices=[net.select(gr,st,g,2,forbidden,mode='ar' if kind=='nolocal' else kind) for g in gs]
                eff=[]
                for c in choices:
                    assert len(set(c))==2 and not set(c).intersection(forbidden) and all(st[i]==0 for i in c)
                    p=tuple(sorted(c))
                    if p not in cache:cache[p]=ctx.effect(p)
                    eff.append(cache[p])
                gap=(np.array(gs)-eff).max(1)
                hit=gap<=1e-9
                swap=((np.array(gs)[::-1]-eff).max(1)<=1e-9).mean()
                if kind in refs:
                    assert int(hit.all())==int(ref['both'])
                    assert abs(np.maximum(gap,0).mean()-float(ref['shortfall']))<1e-7
                rows.append(dict(group=group,graph=graph,day=day,mask=mask,mode=mode,model=kind,seed=seed,
                           chosen_a='-'.join(map(str,choices[0])),chosen_b='-'.join(map(str,choices[1])),
                           both=int(hit.all()),changed=int(set(choices[0])!=set(choices[1])),
                           hit_a=int(hit[0]),hit_b=int(hit[1]),matched=hit.mean(),swapped=swap,
                           shortfall=np.maximum(gap,0).mean()))
        if (n+1)%150==0:print('checked',n+1,flush=True)
    write('predictions.csv',rows)
    for group in ('pilot','fresh'):
        for mode in ('priority','cross'):
            for kind in ('direct','critic_pool','film_z','ar','nolocal','static','no_residual','no_overlap','rule'):
                s=[r for r in rows if r['group']==group and r['mode']==mode and r['mask']=='ban' and r['model']==kind]
                print(group,mode,kind,len(s),sum(r['both'] for r in s),round(np.mean([r['shortfall'] for r in s]),4))
    print('DONE')
if __name__=='__main__':evaluate()
