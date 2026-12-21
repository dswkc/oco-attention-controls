from trial import *
import move,benchmark
base=move.policy
models=['OCO','Self','Hybrid','Uniform','Rank','Shared','Permuted','Direct','Present','Shuffled','History','Budget','PSO','LSHADE','CMAES_auto']
def run3(tup):
    fid,d,i,b,rep=tup
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    s=93100000+rep*1000000+fid*10000+d*100+i
    x=10*np.random.RandomState(s).rand(N,d)-5.
    rows=[];curves=[]
    def f(z):return float(prob(np.clip(z,-5.,5.)))
    init=None
    order=np.random.default_rng(s+71).permutation(models).tolist()
    for m in order:
        prob.reset()
        rng=np.random.default_rng(s+49000000)
        def new(X,f,p,kind):
            if kind=='Permuted':
                a=base(X,f,p,'Direct')
                return a[rng.permutation(len(X))]
            return base(X,f,p,kind)
        move.policy=new
        t=time.perf_counter()
        if m in ('Self','Hybrid','Shared','Uniform','Permuted'):
            v,_,x0,_,_,_=move.one(m,f,d,s,api.params,budget=b)
            assert np.array_equal(x,x0)
        elif m in ('OCO','Rank','Direct','History','Present','Shuffled'):
            v,_,x0,_,_,_=api.evaluate(m,f,d,s,api.params,budget=b)
            assert np.array_equal(x,x0)
        elif m=='Budget':
            v,pts,a=play(m,f,d,s,b,weights['full']);assert np.array_equal(x,pts[:N])
        else:v=external(m,f,x,s,b)
        elapsed=time.perf_counter()-t
        assert np.isfinite(v).all() and len(v)==prob.state.evaluations and N<=len(v)<=b
        if init is None:init=v[:N].copy()
        else:assert np.array_equal(init,v[:N])
        err=np.maximum(0.,np.minimum.accumulate(np.pad(v,(0,b-len(v)),mode='edge'))-prob.optimum.y)
        assert err[N-1]>0
        y=err/err[N-1];hit=np.flatnonzero(y<=.1)
        rows.append([b,fid,prob.meta_data.name,d,i,s,m,len(v),prob.optimum.y,err[19],err[-1],float(y[-1]),int(len(hit)>0),int(hit[0]+1) if len(hit) else b,elapsed*1e3,rep])
        curves.append(err)
    c=base(x,init,0.,'Direct')@x;r=base(x,init,0.,'Rank')@x
    radius=np.linalg.norm(x-x.mean(0))/np.sqrt(N)
    stats=[fid,d,i,s,rep,np.linalg.norm(c-c.mean(0))/np.sqrt(N)/radius,np.linalg.norm(c.mean(0)-r[0])/radius, np.linalg.norm(c.mean(0)-x.mean(0))/radius]
    assert np.allclose(c.mean(0), (base(x,init,0.,'Shared')@x)[0])
    return rows,curves,stats
if __name__=='__main__':
    smoke()
    for b in (300,1200):
        jobs=[(fid,d,i,b,rep) for fid in range(1,25) for d in [5,10,20] for i in range(16,21) for rep in range(3)]
        t=time.perf_counter();records=[];curves=[];states=[]
        with Pool(7) as pl:
            for j,(r,c,st) in enumerate(pl.imap(run3,jobs)):
                records+=r;curves+=c;states.append(st)
                if (j+1)%90==0:print(b,j+1,round(time.perf_counter()-t,1),flush=True)
        a=pd.DataFrame(records,columns='budget fid task d instance seed method neval fopt init_error final_error residual success calls ms rep'.split())
        a.to_csv(f'results{b}.csv',index=False)
        pd.DataFrame(states,columns='fid d instance seed rep spread gap_rank gap_uniform'.split()).to_csv(f'states{b}.csv',index=False)
        np.savez_compressed(f'curves{b}.npz',best_error=np.array(curves))
        print(a.groupby('method')[['success','calls','residual','neval','ms']].mean().sort_values('success',ascending=False),flush=True)
