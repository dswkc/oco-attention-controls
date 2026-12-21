"""Recompute all endpoints and paired 24-block statistics from the 300-call traces."""
import os,hashlib,itertools
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import numpy as np,pandas as pd
os.chdir(Path(__file__).resolve().parent)
for fn in ['plan.sha256','solver.sha256']:
    for line in Path(fn).read_text('utf8').splitlines():
        sha,path=line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
r=pd.read_csv('results.csv',float_precision='round_trip')
v=np.load('traces.npz')['objective']
assert np.array_equal(r.run,np.arange(10800)) and v.shape==(10800,300)
assert np.isfinite(v).all() and (r.budget==300).all()
assert (r.seed==201000000+r.rep*1000000+10000*r.fid+100*r.d+r.instance).all()
assert set(r['method'])=={'Native','Direct','Shared','Permuted','Rank'} and set(r.host)=={'PSO','DE'}
assert set(zip(r.fid,r.d,r.instance,r.rep))==set(itertools.product(range(1,25),(5,10,20),range(31,36),range(3)))
assert r.seed.nunique()==1080 and r.groupby(['seed','host','method']).size().eq(1).all()
assert r.groupby('seed')[['init_error','fopt']].nunique().eq(1).all().all()
groups=r.sort_values('seed').run.to_numpy()
iv=v[groups,:20].reshape(1080,10,20)
assert (iv==iv[:,:1]).all()
e=np.maximum(0,np.minimum.accumulate(v,1)-r.fopt.to_numpy()[:,None])
assert (np.diff(e,axis=1)<=0).all() and (e[:,19]>0).all()
rel=e/e[:,19:20];hit=rel<=.10
np.testing.assert_array_equal(e[:,19],r.init_error)
np.testing.assert_allclose(rel[:,-1],r.residual,rtol=0,atol=0)
np.testing.assert_array_equal(hit[:,-1].astype(int),r.success)
np.testing.assert_array_equal(np.where(hit.any(1),1+np.argmax(hit,1),300),r.calls)
boot=np.random.default_rng(20261221).integers(0,24,(10000,24))
def ci(z):
    assert z.shape==(24,)
    return list(np.percentile(z[boot].mean(axis=1),[2.5,97.5]))
stats=[];pairs=[];paths=[]
for host,a in r.groupby('host',sort=False):
    for method,g in a.groupby('method',sort=False):
        assert len(g)==1080
        stats.append([host,method,g.success.sum(),g.success.mean(),g.calls.mean(),g.residual.mean(),g.residual.median(),*ci(g.groupby('fid').success.mean().to_numpy())])
        y=hit[g.run.to_numpy()].mean(0)
        for t in range(20,301):paths.append([host,method,t,y[t-1]])
    for method,control in [('Direct','Permuted'),('Direct','Shared'),('Direct','Native'),('Direct','Rank'),('Permuted','Native'),('Shared','Native'),('Rank','Native')]:
        p=a.pivot(index=['fid','seed'],columns='method',values=['success','calls','residual'])
        delta=p.xs(method,axis=1,level=1)-p.xs(control,axis=1,level=1)
        u=delta.groupby(level='fid').mean()
        z=u.success.to_numpy();rr=u.residual.to_numpy();cc=u.calls.to_numpy()
        pairs.append([host,control,z.mean()*100,*ci(z*100),method,int((delta.success>0).sum()),int((delta.success<0).sum()),int((delta.success==0).sum()),int((z>0).sum()),int((z<0).sum()),int((z==0).sum()),cc.mean(),*ci(cc),rr.mean(),*ci(rr)])
summary=pd.DataFrame(stats,columns='host method hits success calls residual median_residual lo_success hi_success'.split())
contrasts=pd.DataFrame(pairs,columns='host control diff_pp lo_pp hi_pp method paired_wins paired_losses paired_ties functions_won functions_lost functions_tied delta_calls lo_calls hi_calls delta_residual lo_residual hi_residual'.split())
summary.to_csv('summary.csv',index=False)
contrasts[contrasts.method=='Direct'].to_csv('contrasts.csv',index=False)
contrasts[contrasts.method!='Direct'].to_csv('posthoc.csv',index=False)
pd.DataFrame(paths,columns='host method budget success'.split()).to_csv('paths.csv',index=False)
r.groupby(['host','method','d'])[['success','calls','residual']].mean().reset_index().to_csv('by_dimension.csv',index=False)
r.groupby(['host','method','fid'])[['success','calls','residual']].mean().reset_index().to_csv('by_function.csv',index=False)
print('Verified 10,800 records and 3,240,000 calls across 1,080 common starts. Success CI units in summary = fraction; contrasts = percentage points.')
print(summary.round(5).to_string(index=False))
print(contrasts.round(4).to_string(index=False))
