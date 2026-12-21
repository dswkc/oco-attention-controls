"""Secondary scalar-query reference check. Does not import experiment.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,ioh
from frozen import features,attention
os.chdir(Path(__file__).resolve().parent)
weights=dict(np.load('direct.npz'))
archive=np.load('traces.npz')['objective']
table=pd.read_csv('results.csv')
n=0
for row in table.itertuples():
    if row.d!=(5,10,20)[row.fid%3] or row.instance!=31+row.fid%5 or row.rep!=(row.fid+1)%3:continue
    s=row.seed;d=row.d
    prob=ioh.get_problem(row.fid,instance=row.instance,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    pts=10*np.random.RandomState(s).rand(20,d)-5
    vgen=np.random.default_rng(s+10000000);pgen=np.random.default_rng(s+49000000)
    vel=vgen.uniform(-1,1,pts.shape)
    gen=np.random.default_rng(s+20000000)
    donors=gen.random((14,20,20));uniforms=gen.random((14,20,d));forced=gen.integers(d,size=(14,20))
    val=np.array([prob(x) for x in pts]);mem=pts.copy();pb=val.copy()
    trace=list(val)
    for t in range(14):
        if row.host=='PSO':
            a=vgen.random(pts.shape);b=vgen.random(pts.shape)
            goal=mem[pb.argmin()]
            vel=np.clip(.7298*vel+1.49618*a*(mem-pts)+1.49618*b*(goal-pts),-2,2)
            U=pts+vel
        else:
            U=pts.copy()
            for i in range(20):
                take=[j for j in np.argsort(donors[t,i]) if j!=i][:3]
                m=pts[take[0]]+.5*(pts[take[1]]-pts[take[2]])
                mask=uniforms[t,i]<.9
                mask[forced[t,i]]=True
                U[i,mask]=m[mask]
        if row.method!='Native':
            if row.method=='Rank':
                r=np.array([((val<x).sum()+.5*((val==x).sum()-1))/19 for x in val])
                w=np.exp(-8*r)
                c=(w/w.sum())@pts
            else:
                c=attention(weights,*features(pts,val,t/14))@pts
                if row.method=='Shared': c=c.mean(0)
                if row.method=='Permuted':c=c[pgen.permutation(20)]
            U=.75*U+.25*c
        Y=np.clip(U,-5,5)
        for i in range(20):
            y=prob(Y[i]);trace.append(y)
            if row.host=='PSO' or y<=val[i]:pts[i]=Y[i];val[i]=y
            if row.host=='PSO' and y<pb[i]:pb[i]=y;mem[i]=Y[i]
    np.testing.assert_array_equal(trace,archive[row.run])
    n+=1
assert n==240
print(n,'scalar reference trajectories,',n*300,'objective values identical.')
