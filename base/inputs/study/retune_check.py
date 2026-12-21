from pathlib import Path
import pandas as pd,numpy as np,hashlib,os
from itertools import product
os.chdir(Path(__file__).parent)
for l in open('retune.sha256'):
 h,p=l.split();assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
T=lambda f:pd.read_csv(f+'.csv',float_precision='round_trip')
t=T('retune_validation');v=np.load('retune_validation.npz')['residual']
assert v.shape==(5184,561) and (np.diff(v,axis=1)<=0).all() and (v[:,0]==1).all()
assert np.array_equal((v[:,-1]+v.mean(1))/2,t.score)
pd.testing.assert_frame_equal(t[t.method=='Direct'].drop(columns=['method','rank']),T('direct_original'),check_exact=False,atol=1.e-12,rtol=1e-10)
assert t.groupby(['method','idx']).size().eq(72).all()
assert np.array_equal(t['rank'],t.groupby(['method','task','d','rep']).score.rank())
g=t.groupby(['method','idx'])['rank'].mean().unstack()
grid=np.array(list(product([.35,.65,.95],[.20,.50],[.25,.55,.85])))
w=g.idxmin(axis=1)
print(w,grid[w])
rows=[];idx=np.random.default_rng(20261221).integers(0,24,(10000,24))
for b in (300,1200):
 a=T(f'retune{b}');e=np.load(f'retune{b}.npz')['best_error']
 assert e.shape==(4320,b) and (np.diff(e,axis=1)<=0.).all() and np.isfinite(e).all()
 assert a.instance.between(26,30).all() and a.seed.nunique()==1080 and a.groupby('seed').init_error.nunique().eq(1).all()
 assert a.groupby('seed').method.nunique().eq(4).all() and np.array_equal(w.loc[a.method],a.idx)
 assert np.array_equal(e[:,19],a.init_error) and np.array_equal(e[:,-1]/e[:,19],a.residual) and np.array_equal(a.residual<=.1,a.success)
 assert np.array_equal(a.calls,np.where(a.success,(e/e[:,19,None]<=.1).argmax(1)+1,b))
 q=a.groupby(['fid','method']).success.mean().unstack()
 for m,u in a.groupby('method'):
    z=(q.Direct-q[m]).to_numpy();assert len(z)==24
    rows.append([b,m,*grid[w[m]],u.success.sum(),u.success.mean(),u.calls.mean(),u.residual.mean(),z.mean(),*np.percentile(z[idx].mean(1),[2.5,97.5])])
s=pd.DataFrame(rows,columns='budget method alpha b c hits success calls residual difference low high'.split())
print(s.round(6).to_string(index=False));s.to_csv('retune_summary.csv',index=False)
