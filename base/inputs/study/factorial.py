from experiment import *
class Tracer(move.Move):
    def mix(self,j,proposal):
        w=super().mix(j,proposal)
        if len(self.raw)<N:self.raw.append(w.copy())
        return w
def one_case(job):
    fid,d,i,rep=job;s=95100000+rep*1000000+fid*10000+d*100+i
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    def f(z):return float(prob(np.clip(z,-5.,5.)))
    x=np.random.RandomState(s).rand(N,d)*10.-5.
    rows=[];paths=[];arrays=[];init=None
    for b,c in [(0.,0.),(.5,0.),(0.,.55),(.5,.55)]:
        for m in ['Direct','Permuted','Shared','Rank']:
            prob.reset();seen={};v=[]
            def oracle(x):
                if len(v)==300:raise Budget
                y=f(x);v.append(y);seen[x.tobytes()]=y;return y
            rng=np.random.default_rng(s+49000000)
            def new(X,f,p,kind):
                if kind=='Permuted':return base(X,f,p,'Direct')[rng.permutation(len(X))]
                return base(X,f,p,kind)
            move.policy=new
            a=Tracer(oracle,d,(-5.,5.),pop_size=20,iters=14,seed=s)
            a.seen=seen;a.kind=m;a.tune=(.65,b,c);a.rng=np.random.default_rng(s+80000000);a.raw=[]
            try:a.optimize()
            except Budget:pass
            assert len(v)==prob.state.evaluations==300
            if init is None:init=np.array(v[:N])
            assert np.array_equal(init,v[:N])
            e=np.maximum(0.,np.minimum.accumulate(v)-prob.optimum.y)
            y=e/e[19];hit=np.flatnonzero(y<=.1)
            rows.append([fid,d,i,rep,s,b,c,m,prob.optimum.y,e[19],y[-1],int(len(hit)>0),int(hit[0]+1) if len(hit) else 300])
            paths.append(e)
            if m=='Direct':
                cent=base(x,init,0.,'Direct')@x
                alt=np.array(a.raw)[:,None]+.65*(cent[None]-cent[:,None])
                h=np.array([list(map(f,row)) for row in alt])
                assert np.array_equal(np.diag(h),v[N:2*N]);arrays.append(h)
    return rows,paths,arrays
if __name__=='__main__':
    jobs=[(fid,d,i,r) for fid in range(1,25) for d in [5,10,20] for i in range(21,26) for r in range(3)]
    with Pool(7) as pl:r=pl.map(one_case,jobs)
    a=pd.DataFrame([row for rows,_,_ in r for row in rows],columns='fid d instance rep seed b c method fopt init_error residual success calls'.split())
    a.to_csv('factorial.csv',index=False)
    np.savez_compressed('factorial.npz',best_error=np.vstack([q[1] for q in r]),first=np.vstack([q[2] for q in r]))
    print(a.groupby(['b','c','method'])[['success','calls','residual']].mean())
