"""Frozen assignment transfer: plain PSO and DE with four diagnostic controls."""
from pathlib import Path
import os, sys, hashlib, itertools, time
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import numpy as np
import pandas as pd
import ioh
from importlib.metadata import version
from frozen import features, attention
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
N,B,G=20,300,14
METHODS=['Native','Direct','Shared','Permuted','Rank']
HOSTS=['PSO','DE']
for line in Path('plan.sha256').read_text('utf8').splitlines():
    sha,path=line.split()
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
W=dict(np.load('direct.npz'))

def schedule(s,d):
    a=np.random.default_rng(s+10000000)
    v=a.uniform(-1,1,(N,d));pso=a.random((G,2,N,d))
    a=np.random.default_rng(s+20000000)
    pool=a.random((G,N,N));idx=np.arange(N);pool[:,idx,idx]=np.inf
    ids=pool.argsort(axis=2)[:,:,:3]
    assert (ids!=idx[None,:,None]).all()
    assert (np.diff(np.sort(ids,axis=2),axis=2)>0).all()
    mask=a.random((G,N,d))<.9
    mask[np.arange(G)[:,None],idx[None,:],a.integers(0,d,(G,N))]=True
    assert mask.any(2).all()
    a=np.random.default_rng(s+49000000)
    shuffle=np.array([a.permutation(N) for _ in range(G)])
    return v,pso,ids,mask,shuffle

def center(X,f,t,mode,shuffle):
    if mode=='Rank':
        _,inv,counts=np.unique(f,return_inverse=True,return_counts=True)
        rank=(counts.cumsum()-.5*(counts+1))[inv]/(N-1)
        w=np.exp(-8*rank)
        return (w/w.sum())@X
    z=attention(W,*features(X,f,t/G))@X
    if mode=='Direct':return z
    if mode=='Shared':return z.mean(0)
    if mode=='Permuted':return z[shuffle[t]]
    raise ValueError(mode)

def one(prob,x0,tape,host,method,lam=.25):
    prob.reset()
    v,pso,ids,mask,shuffle=tape
    values=np.empty((G+1,N))
    X=x0.copy()
    values[0]=prob(X);f=values[0].copy()
    if host=='PSO':mem=X.copy();best=f.copy()
    for t in range(G):
        if host=='PSO':
            gbest=mem[np.argmin(best)]
            r1,r2=pso[t]
            v=np.clip(.7298*v+1.49618*r1*(mem-X)+1.49618*r2*(gbest-X),-2,2)
            U=X+v
        elif host=='DE':
            i,j,k=ids[t].T
            U=np.where(mask[t],X[i]+.5*(X[j]-X[k]),X)
        else:raise ValueError(host)
        if method!='Native':
            U=(1-lam)*U+lam*center(X,f,t,method,shuffle)
        y=np.clip(U,-5,5)
        values[t+1]=prob(y);val=values[t+1]
        if host=='PSO':
            X,f=y,val
            keep=val<best
            mem[keep]=y[keep];best[keep]=val[keep]
        else:
            keep=val<=f
            X[keep]=y[keep];f[keep]=val[keep]
    assert prob.state.evaluations==B and np.isfinite(values).all()
    return values.ravel()

def preflight():
    rng=np.random.default_rng(42)
    for d in [5,10,20]:
        x=rng.uniform(-5,5,(N,d));tape=schedule(123,d)
        p=ioh.get_problem(1,instance=1,dimension=d,problem_class=ioh.ProblemClass.BBOB)
        f=np.asarray(p(x));p.reset()
        np.testing.assert_array_equal(f,[p(u) for u in x])
        w=attention(W,*features(x,f,0.))
        assert w.min()>=0; np.testing.assert_allclose(w.sum(1),1)
        z=center(x,f,0,'Direct',tape[-1])
        np.testing.assert_allclose(z.mean(0),center(x,f,0,'Shared',tape[-1]))
        np.testing.assert_allclose(z[tape[-1][0]],center(x,f,0,'Permuted',tape[-1]))
        np.testing.assert_allclose(center(x,f,0,'Rank',tape[-1]),np.average(x,0,weights=np.exp(-8*np.argsort(np.argsort(f))/19)))
        for host in HOSTS:
            native=one(p,x,tape,host,'Native')
            for method in METHODS[1:]:
                np.testing.assert_array_equal(native,one(p,x,tape,host,method,lam=0))
    print('Checks passed: batch order, normalized attention, row reassignment, rank weighting and 24 null blends.',flush=True)

def main():
    print(sys.version.split()[0], 'ioh',version('ioh'),'numpy',np.__version__,'pandas',pd.__version__,flush=True)
    preflight()
    begin=time.perf_counter();records=[];traces=[]
    for fid in range(1,25):
        for d,inst in itertools.product((5,10,20),range(31,36)):
            p=ioh.get_problem(fid,instance=inst,dimension=d,problem_class=ioh.ProblemClass.BBOB)
            for rep in range(3):
                s=201000000+rep*1000000+fid*10000+d*100+inst
                x=10*np.random.RandomState(s).rand(N,d)-5.
                tape=schedule(s,d);initial=None
                for host,method in itertools.product(HOSTS,METHODS):
                    vals=one(p,x,tape,host,method)
                    if initial is None:initial=vals[:N]
                    assert np.array_equal(initial,vals[:N])
                    err=np.maximum(0,np.minimum.accumulate(vals)-p.optimum.y)
                    assert err[N-1]>0
                    rel=err/err[N-1]
                    hits=np.where(rel<=.1)[0]
                    records.append((len(traces),fid,d,inst,rep,s,host,method,B,p.optimum.y,err[N-1],rel[-1],int(len(hits)>0),1+int(hits[0]) if len(hits) else B))
                    traces.append(vals)
        print('function',fid,'runs',len(records),'elapsed seconds',round(time.perf_counter()-begin,3),flush=True)
    df=pd.DataFrame(records,columns='run fid d instance rep seed host method budget fopt init_error residual success calls'.split())
    df.to_csv('results.csv',index=False)
    np.savez_compressed('traces.npz',objective=np.asarray(traces))
    print('Completed: raw objective traces saved, including misses.',flush=True)
if __name__=='__main__':main()
