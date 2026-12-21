from pathlib import Path
import numpy as np,pandas as pd,os,hashlib
from scipy.stats import rankdata
os.chdir(Path(__file__).parent)
for fn in ['factorial.sha256']:
 for line in Path(fn).read_text().splitlines():
    h,p=line.split();assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
a=pd.read_csv('factorial.csv',float_precision='round_trip');b=np.load('factorial.npz');e=b['best_error'];F=b['first']
assert e.shape==(17280,300) and (np.diff(e,axis=1)<=0).all() and (e>=0).all() and np.isfinite(F).all()
assert a.groupby('seed').size().eq(16).all() and a.seed.nunique()==1080 and not a.duplicated(['seed','method','b','c']).any()
assert a.groupby('seed').init_error.nunique().eq(1).all()
assert np.array_equal(a.residual,e[:,-1]/e[:,19]) and np.array_equal(a.success,a.residual<=.1)
assert np.array_equal(a.calls,np.where(a.success,(e<=e[:,19,None]*.1).argmax(1)+1,300))
p=a[a.method=='Direct'].copy()
assert np.allclose(np.minimum(p.init_error,np.diagonal(F,axis1=1,axis2=2).min(1)-p.fopt),e[p.index,39])
p['midrank']=((rankdata(F,axis=2)-1)/19).diagonal(axis1=1,axis2=2).mean(1)
p.to_csv('factorial_probe.csv',index=False)
idx=np.random.default_rng(20261221).integers(0,24,(10000,24))
def ci(z):
    q=np.array(z);assert q.size==24
    return [q.mean(),*np.percentile(q[idx].mean(axis=1),[2.5,97.5])]
stats=[]
for (u,v),g in a.groupby(['b','c']):
    q=g.groupby(['fid','method']).success.mean().unstack()
    pr=p[(p.b==u)&(p.c==v)].groupby('fid').midrank.mean()
    stats.append([u,v,*ci(pr),*q.mean()[['Direct','Permuted','Shared','Rank']],*ci(q.Direct-q.Permuted)])
df=pd.DataFrame(stats,columns='b c rank low high Direct Permuted Shared Rank delta lo hi'.split());df.to_csv('factorial_summary.csv',index=False)
print(df.round(6).to_string(index=False))
