from value import *
from hashlib import sha256
weights=dict(np.load('coeff.npz'))
models=['OCO','Rank','History','One','Three','Budget','NoPast','Switch','PSO','LSHADE','CMAES_auto']
def external(m,fun,x,s,b,warm=False):
    v=[]
    def f(xx):
        if not v and not warm: assert np.array_equal(np.array(xx)[:len(x)],x)
        if not v:np.testing.assert_allclose(np.array(xx)[:len(x)],x,atol=1.e-10,rtol=0)
        n=min(b-len(v),len(xx));vals=[fun(z) for z in xx[:n]]
        v.extend(vals)
        return vals+[1e70]*(len(xx)-n)
    opts={} if m=='CMAES_auto' else {'population_size':20}
    if m=='LSHADE':opts.update(x_tol=-1.,f_tol=-1.)
    getattr(mn,m.split('_auto')[0])(f,[(-5.,5.)]*x.shape[1],x0=x.tolist(),maxevals=b,seed=s,options=opts).optimize()
    return np.array(v)
def run(tup):
    fid,d,i,b=tup
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    s=91600000+fid*10000+d*100+i
    x=10*np.random.RandomState(s).rand(N,d)-5.
    rows=[];curves=[]
    def f(z):return float(prob(np.clip(z,-5.,5.)))
    init=None
    order=np.random.default_rng(s+71).permutation(models).tolist()
    for m in order:
        prob.reset();t=time.perf_counter()
        if m in ('OCO','Rank','History'):
            v,_,x0,_,_,_=api.evaluate(m,f,d,s,api.params,budget=b)
            assert np.array_equal(x,x0)
        elif m in ('One','Three','Budget','NoPast'):
            v,pts,a=play(m,f,d,s,b,weights['nohist' if m=='NoPast' else 'full'])
            assert np.array_equal(x,pts[:N])
        elif m=='Switch':
            end=b//3
            v,pts,_=play('Rank',f,d,s,b,end=end)
            assert np.array_equal(x,pts[:N])
            xx=np.clip(pts[np.argsort(v,kind='stable')],-5,5)
            ii=np.unique(xx,axis=0,return_index=True)[1]
            elite=xx[np.sort(ii)[:N]]
            assert len(elite)==N
            v=np.r_[v,external('CMAES_auto',f,elite,s,b-end,True)]
        else:v=external(m,f,x,s,b)
        elapsed=time.perf_counter()-t
        assert np.isfinite(v).all() and len(v)==prob.state.evaluations and N<=len(v)<=b
        if init is None:init=v[:N].copy()
        else:assert np.array_equal(init,v[:N])
        err=np.maximum(0.,np.minimum.accumulate(np.pad(v,(0,b-len(v)),mode='edge'))-prob.optimum.y)
        assert err[N-1]>0
        y=err/err[N-1];hit=np.flatnonzero(y<=.1)
        rows.append([b,fid,prob.meta_data.name,d,i,s,m,len(v),prob.optimum.y,err[19],err[-1],float(y[-1]),int(len(hit)>0),int(hit[0]+1) if len(hit) else b,elapsed*1e3])
        curves.append(err)
    return rows,curves
def smoke():
    for d in (5,10,20):
        fun=problem('L1',d,120);s=388;b=300
        vals,*_=api.evaluate('Rank',fun,d,s,api.params,budget=b)
        other=play('Rank',fun,d,s,b)[0]
        assert np.array_equal(vals,other)
    X=np.random.default_rng(59).normal(size=(20,5));u=np.arange(20);old=(X*.9,u-1)
    ix=np.random.default_rng(61).permutation(20)
    a,c=phi(X,u,old,.7,40);b,_=phi(X[ix],u[ix],(old[0][ix],old[1][ix]),.7,40)
    np.testing.assert_allclose(a[ix][:,ix,:],b,atol=1.e-7)
    assert c==41
    print('Rank reproduction and permutation checks passed', flush=True)
if __name__=='__main__':
    smoke()
    for b in (300,1200):
        jobs=[(fid,d,i,b) for fid in range(1,25) for d in [5,10,20] for i in range(11,16)]
        t=time.perf_counter();records=[];curves=[]
        with Pool(7) as pl:
            for j,(r,c) in enumerate(pl.imap(run,jobs)):
                records+=r;curves+=c
                if (j+1)%120==0:print(b,j+1,round(time.perf_counter()-t,1),flush=True)
        a=pd.DataFrame(records,columns='budget fid task d instance seed method neval fopt init_error final_error residual success calls ms'.split())
        a.to_csv(f'results{b}.csv',index=False,encoding='utf-8-sig')
        np.savez_compressed(f'curves{b}.npz',best_error=np.array(curves))
        print(a.groupby('method')[['success','calls','residual','neval','ms']].mean().sort_values('success',ascending=False),flush=True)
