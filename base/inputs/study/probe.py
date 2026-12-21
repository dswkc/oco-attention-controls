from experiment import *
from scipy.stats import rankdata
def probe(job):
    fid,d,i,s=job
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    f=lambda z:float(prob(np.clip(z,-5.,5.)))
    v,_,pts,*_=move.one('Direct',f,d,s,api.params,budget=300,logpoints=True)
    X=pts[:N];init=v[:N]; raw=[]
    class Tracer(move.Move):
        def mix(self,j,proposal):
            w=super().mix(j,proposal)
            raw.append(w.copy())
            return w
    seen={};scores=[]
    def objective(x):
        if len(scores)==40:raise Budget
        val=f(x);seen[x.tobytes()]=val;scores.append(val);return val
    a=Tracer(objective,d,(-5.,5.),pop_size=20,iters=14,seed=s)
    a.seen=seen;a.kind='Direct';a.tune=api.params;a.rng=np.random.default_rng(s+80000000)
    try:a.optimize()
    except Budget:pass
    assert np.array_equal(scores,v[:40])
    c=base(X,init,0.,'Direct')@X
    z=.35*X[:,None]+.65*c[None]
    r=np.asarray(raw[:N])
    alt=r[:,None]+.65*(c[None]-c[:,None])
    assert np.array_equal(np.clip(alt[np.arange(N),np.arange(N)],-5,5),pts[20:40])
    F=np.array([[list(map(f,row)) for row in zz] for zz in [z,alt]])
    assert np.array_equal(np.diag(F[1]),v[20:40])
    return F,init
if __name__=='__main__':
    data=pd.read_csv('states300.csv')
    jobs=list(data[['fid','d','instance','seed']].itertuples(index=False,name=None))
    with Pool(6) as pool:a=pool.map(probe,jobs)
    np.savez_compressed('first.npz',cost=np.stack([x[0] for x in a]),initial=np.stack([x[1] for x in a]))
    print(len(a),'states. First-generation identity checked.')
