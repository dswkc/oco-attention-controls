from pathlib import Path
import os,sys,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,ioh,minionpy as mn
from multiprocessing import Pool
ROOT=Path(__file__).parent.resolve()
sys.path.insert(0,str(ROOT/'engine'))
import compare as api
os.chdir(ROOT)
B=300
algos=['PSO','Differential_Evolution','LSHADE','NLSHADE_RSP','LSRTDE','CMAES']
def job(it):
    fid,d,i=it
    seed=91600000+fid*10000+d*100+i
    x=np.random.RandomState(seed).rand(20,d)*10.-5.
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    fopt=prob.optimum.y
    assert np.allclose(prob.bounds.lb,-5.) and np.allclose(prob.bounds.ub,5.)
    rows=[];curves=[]
    def f(z):return float(prob(np.clip(z,-5.,5.)))
    init=None
    for m in api.full+algos+['CMAES_auto']:
        prob.reset()
        if m in api.full:
            vals,_,x0,_,_,_=api.evaluate(m,f,d,seed,api.params,budget=B)
            assert np.array_equal(x0,x) and len(vals)==B
        else:
            vals=[]
            def oracle(xx):
                if not vals:assert np.array_equal(np.array(xx)[:20],x)
                n=min(len(xx),B-len(vals))
                batch=[f(r) for r in xx[:n]]
                vals.extend(batch)
                return batch+[1.e70]*(len(xx)-n)
            opts={} if m=='CMAES_auto' else {'population_size':20}
            if m in algos[1:5]:opts.update(x_tol=-1.,f_tol=-1.)
            opt=getattr(mn,m.split('_auto')[0])(oracle,[(-5.,5.)]*d,x0=x.tolist(),maxevals=B,seed=seed,options=opts)
            opt.optimize()
        v=np.asarray(vals)
        assert np.isfinite(v).all() and len(v)==prob.state.evaluations and 20<=len(v)<=B
        if init is None:init=v[:20].copy()
        else:assert np.array_equal(init,v[:20])
        err=np.maximum(np.minimum.accumulate(np.pad(v,(0,B-len(v)),mode='edge'))-fopt,0.)
        assert err[19]>0
        y=err/err[19];hit=np.flatnonzero(y<=.1)
        rows.append((fid,prob.meta_data.name,d,i,seed,m,len(v),fopt,err[19],err[-1],float(y[-1]),int(len(hit)>0),int(hit[0]+1) if len(hit) else B))
        curves.append(err)
    return rows,curves
if __name__=='__main__':
    jobs=[(fid,d,i) for fid in range(1,25) for d in [5,10,20] for i in range(1,11)]
    t=time.perf_counter();records=[];curves=[]
    with Pool(7) as pl:
        for j,(r,c) in enumerate(pl.imap(job,jobs)):
            records+=r;curves+=c
            if (j+1)%120==0:print(j+1,round(time.perf_counter()-t,1),flush=True)
    data=pd.DataFrame(records,columns='fid task d instance seed method neval fopt init_error final_error residual success calls'.split())
    data.to_csv('results.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed('curves.npz',best_error=np.array(curves))
    print(data.groupby('method')[['success','calls','residual','neval']].mean().sort_values('success',ascending=False))
