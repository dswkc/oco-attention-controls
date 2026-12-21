"""Paired replay, including identically timed baselines and an unseen seed panel."""
from move import *
from multiprocessing import Pool
import json
st=json.loads(Path('settings.json').read_text())
params=tuple(st[k] for k in ('alpha','b','c'))
names=['OCO','Self','Hybrid','Direct','Shared','Rank']
def order(variants,i):
    # Every block is balanced in execution position.
    n=len(variants)
    seq=np.random.default_rng(451730+i//n).permutation(variants)
    return list(np.roll(seq,i%n))
def run(job):
    kind,d,r,offset=job
    code=TEST.index(kind)*100000+100*d+r
    seed=1200000+code+offset
    instance=2400000+code+offset
    fun=bounded(kind,d,instance)
    group=[];paths=[];first=None
    for pos,m in enumerate(order(names,(TEST.index(kind)*3+DIMS.index(d))*30+r)):
        scores,cost,x,sec,cpu,_=one(m,fun,d,seed,params)
        if first is None:first=x.copy()
        else:assert np.array_equal(x,first)
        best=np.maximum(0.,np.minimum.accumulate(scores))
        assert best[POP-1]>0
        y=best/best[POP-1]
        item=dict(task=kind,d=d,rep=r,method=m,position=pos,seed=seed,instance=instance,init=best[POP-1],final=best[-1],residual=y[-1],
            avg_residual=np.mean(y[POP-1:]),ms=sec*1000,cpu_ms=cpu*1000)
        for pct in [50,90,99]:
            idx=np.flatnonzero(y<=1.-pct/100.)
            i=idx[0] if len(idx) else BUDGET-1
            item.update({f'success{pct}':int(len(idx)>0),f'calls{pct}':i+1,f'ms{pct}':cost[i]*1000})
        group.append(item);paths.append(best)
    return group,paths
def warm():
    for m in names:one(m,problem('Sphere',10,5519),10,5000,params,budget=200)
if __name__=='__main__':
    for label,rep,offset in [('main',30,0),('fresh',12,11000000)]:
        jobs=[(kind,d,r,offset) for kind in TEST for d in DIMS for r in range(rep)]
        np.random.default_rng(998).shuffle(jobs)
        t0=time.perf_counter();records=[];curves=[]
        with Pool(int(os.environ.get('WORKERS','6')),initializer=warm) as pool:
            for i,(group,paths) in enumerate(pool.imap(run,jobs,chunksize=2)):
                records+=group;curves+=paths
                if (i+1)%100==0:print(label,i+1,round(time.perf_counter()-t0,1),flush=True)
        write_csv(label+'.csv',records)
        np.savez_compressed(label+'_curves.npz',best=np.array(curves))
        print(label,'total seconds',time.perf_counter()-t0,flush=True)
