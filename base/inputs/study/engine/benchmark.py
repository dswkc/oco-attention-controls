"""Holdout suite and timing. All variants keep the original optimize() unedited."""
from attention import *
from multiprocessing import Pool
from itertools import permutations
WEIGHTS={m:dict(np.load(m+'.npz')) for m in ['Self','Hybrid']}
ALL=METHODS+['Fixed']
PERM=list(permutations(ALL))
def run_once(method,fun,d,seed,n=POP,budget=BUDGET,bounds=(-5.,5.),logpoints=False):
    assert budget%n==0
    seconds=time.perf_counter
    seen={};cost=[];values=[];points=[];controller=[]
    model=method in ('Self','Hybrid','NoBias')
    lo,hi=bounds
    def objective(x):
        if len(values)>=budget:raise Budget
        val=float(fun(x))
        if model:seen[x.tobytes()]=val
        if logpoints or len(values)<n:points.append(x.copy())
        values.append(val);cost.append(seconds()-start)
        return val
    class Mod(OCO):
        def _ocf(self,i,X):
            if method=='Fixed':g=.58
            else:
                f=np.array([seen[x.tobytes()] for x in X])
                g=infer(WEIGHTS['Hybrid' if method=='NoBias' else method],method=='Hybrid',X,f,lo,hi,i/self.n)
            controller.append(g)
            return feedback(self,i,g)
    cls=OCO if method=='OCO' else Mod
    t0=time.process_time()
    start=seconds()
    try:
        cls(objective,d,bounds,pop_size=n,iters=budget//n-1,seed=seed).optimize()
    except Budget:pass
    total=seconds()-start
    cpu=time.process_time()-t0
    assert len(values)==budget and np.isfinite(values).all()
    return np.asarray(values),np.asarray(cost),np.array(points),total,cpu,np.array(controller)
def pair(job):
    kind,d,r=job
    code=TEST.index(kind)*100000+100*d+r
    seed=1200000+code
    fun=problem(kind,d,2400000+code)
    order=PERM[(TEST.index(kind)*90+DIMS.index(d)*NREP+r)%24]
    # Local NM (d<10 only) may ask beyond bounds. Only project in the later bounded repeat.
    if d<10 and os.environ.get('NATIVE','0')!='1':
        orig_fun=fun
        def fun(x):
            if min(x)<-5. or max(x)>5.:return orig_fun(np.clip(x,-5.,5.))
            return orig_fun(x)
    group=[];paths=[];first=None
    for m in order:
        scores,timepath,x,sec,cpu,g=run_once(m,fun,d,seed)
        if first is None:first=x.copy()
        else:assert np.array_equal(x,first)
        best=np.maximum(0.,np.minimum.accumulate(scores))
        assert best[POP-1]>0
        y=best/best[POP-1]
        item=dict(task=kind,d=d,rep=r,method=m,seed=seed,instance=2400000+code,
            init=best[POP-1],final=best[-1],residual=y[-1],
            avg_residual=np.mean(y[POP-1:]),ms=sec*1000,cpu_ms=cpu*1000,mean_g=np.mean(g) if len(g) else '')
        for pct in [50,90,99]:
            idx=np.flatnonzero(y<=1.-pct/100.)
            i=idx[0] if len(idx) else BUDGET-1
            item.update({f'success{pct}':int(len(idx)>0),f'calls{pct}':i+1,f'ms{pct}':timepath[i]*1000})
        group.append(item);paths.append(best)
    return group,paths
def warm():
    for m in ALL:run_once(m,problem('Sphere',10,5519),10,5000,budget=200)
if __name__=='__main__':
    jobs=[(kind,d,r) for kind in TEST for d in DIMS for r in range(NREP)]
    np.random.default_rng(998).shuffle(jobs)
    t0=time.perf_counter();records=[];curves=[]
    with Pool(int(os.environ.get('WORKERS','6')),initializer=warm) as pool:
        for i,(group,paths) in enumerate(pool.imap(pair,jobs,chunksize=2)):
            records+=group;curves+=paths
            if (i+1)%100==0:print(i+1,round(time.perf_counter()-t0,1),flush=True)
    write_csv('runs.csv',records)
    np.savez_compressed('curves.npz',best=np.array(curves))
    print('held-out suite total seconds',time.perf_counter()-t0)
