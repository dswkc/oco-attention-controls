"""Prespecified paired replay with pluggable frozen temporal weights."""
from temporal import *
names=['OCO','Rank','Direct','Present','Shuffled','History']
full=names.copy()
weights={(kind,key):dict(np.load(kind+str(key)+'.npz')) for key in [2227,6421,9377] for kind in ('History','Present')}
def evaluate(kind,fun,d,seed,tune,n=POP,budget=BUDGET,bounds=(-5.,5.),logpoints=False):
    if kind in ('OCO','Direct','Rank'):return one(kind,fun,d,seed,tune,n,budget,bounds,logpoints)
    tag=kind.split('_');key=2227 if len(tag)==1 else int(tag[1]);mode=tag[0]
    assert mode in ('Shuffled','History','Present')
    assert budget%n==0
    seconds=time.perf_counter;seen={};cost=[];values=[];points=[]
    def objective(x):
        if len(values)>=budget:raise Budget
        val=float(fun(x));seen[x.tobytes()]=val
        if logpoints or len(values)<n:points.append(x.copy())
        values.append(val);cost.append(seconds()-start)
        return val
    t0=time.process_time();start=seconds()
    opt=Clocked(objective,d,bounds,pop_size=n,iters=budget//n-1,seed=seed)
    opt.seen=seen;opt.kind=mode;opt.hist=[];opt.tune=tune;opt.rng=np.random.default_rng(seed+80000000)
    opt.prng=np.random.default_rng(seed+99000000)
    opt.weights=weights[('Present' if mode=='Present' else 'History',key)]
    try:opt.optimize()
    except Budget:pass
    total=seconds()-start;cpu=time.process_time()-t0
    assert len(values)==budget and np.isfinite(values).all()
    return np.asarray(values),np.asarray(cost),np.array(points),total,cpu,None
def run(job):
    kind,d,r,offset=job
    code=TEST.index(kind)*100000+100*d+r
    seed=1200000+code+offset
    instance=2400000+code+offset
    fun=bounded(kind,d,instance)
    group=[];paths=[];first=None
    for pos,m in enumerate(order(names,(TEST.index(kind)*3+DIMS.index(d))*30+r)):
        scores,cost,x,sec,cpu,_=evaluate(m,fun,d,seed,params)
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
    for m in names:evaluate(m,problem('Sphere',10,5519),10,5000,params,budget=200)
if __name__=='__main__':
    for label,rep,offset in [('new',12,23000000),('replay',30,0),('seeds',12,23000000)]:
        names=full.copy() if label!='seeds' else [mode+'_'+str(key) for mode in ('Present','Shuffled','History') for key in (6421,9377)]
        jobs=[(kind,d,r,offset) for kind in TEST for d in DIMS for r in range(rep)]
        np.random.default_rng(998).shuffle(jobs)
        t0=time.perf_counter();records=[];curves=[]
        with Pool(int(os.environ.get('WORKERS','7')),initializer=warm) as pool:
            for i,(group,paths) in enumerate(pool.imap(run,jobs,chunksize=2)):
                records+=group;curves+=paths
                if (i+1)%100==0:print(label,i+1,round(time.perf_counter()-t0,1),flush=True)
        write_csv(label+'.csv',records)
        np.savez_compressed(label+'_curves.npz',best=np.array(curves))
        print(label,'total seconds',time.perf_counter()-t0,flush=True)
