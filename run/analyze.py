"""Reproduce the main comparative tables from raw queries. No solver imports."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,hashlib
os.chdir(Path(__file__).parent)
def read(k):return pd.read_csv(k+'.csv',float_precision='round_trip')
for f in Path('.').glob('*.sha256'):
 for line in f.read_text().splitlines():
    hv,p=line.split(maxsplit=1);assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==hv,p
ind=np.random.default_rng(20261221).integers(0,24,(10000,24))
def ci(x):
 y=np.array(x);assert len(y)==24 and np.isfinite(y).all()
 return (y.mean(),*np.percentile(y[ind].mean(1),[2.5,97.5]))
rows=[];tests=[]
def stats(src,t,comparisons):
 g=t.groupby(['method','fid'])[['success','calls','residual']].mean()
 for m,u in g.groupby(level=0):
    v=t[t.method==m]
    rows.append([src,m,len(v),int(v.success.sum()),*ci(100*u.success),u.calls.mean(),u.residual.mean()])
 for a,b in comparisons:
    z=g.loc[a]-g.loc[b]
    tests.append([src,a,b,*ci(100*z.success),*ci(z.calls),*ci(z.residual)])
def check(k,size):
 t=read(k);assert len(t)==size
 v=np.load(k+'.npz')['objective']
 assert v.shape==(size,300) and np.isfinite(v).all()
 z=(np.minimum.accumulate(v,axis=1)-t.fopt.to_numpy()[:,None]).clip(min=0)
 np.testing.assert_array_equal(z[:,19],t.init_error)
 ratio=z/z[:,19,None]
 np.testing.assert_allclose(ratio[:,-1],t.residual,rtol=1.e-13)
 np.testing.assert_array_equal(ratio[:,-1]<=.1,t.success)
 np.testing.assert_array_equal(np.where(t.success,(ratio<=.1).argmax(1)+1,300),t.calls)
 assert (t.groupby('seed').init_error.nunique()==1).all()
 assert not t.duplicated(['seed','method','fit']).any()
 assert t.groupby(['method','fit']).size().eq(1080).all()
 return t
a=check('fixed',20520);b=check('additional',6480);s=check('scaled',17280)
x=pd.concat([a,b]);assert x.groupby('seed').init_error.nunique().max()==1
j=read('../transfer/results');p=pd.concat([x[['seed','init_error']],j[['seed','init_error']]])
assert p.seed.nunique()==1080 and p.groupby('seed').init_error.nunique().max()==1
stats('fixed',x,[('Direct',m) for m in ['OCO','Permuted','Rank']]+[('Gain',m) for m in ['Interp','FullRank','GainPerm','GainShared','Rank']]+[('Interp','InterpPerm'),('FullRank','FullRankPerm'),('Interp','Rank')])
stats('scaled',s,[('GainSharp',m) for m in ['Gain','SharpPerm','Interp','Rank']]+[('InterpFlat','Interp'),('Gain','Interp')])
for h,t in j.groupby('host'):stats(h,t,[('Direct',k) for k in ['Native','Shared','Permuted','Rank']])
t=read('clock');a=np.load('clock.npz');ms=a['completion_ms'];v=a['objective']
assert len(t)==3024 and t.groupby('method').size().eq(432).all()
tt=read('deadlines')
for (limit,uses),g in tt.groupby(['limit_ms','uses']):
    d=t.merge(g,on=['fid','d','instance','rep','seed','method'],how='left',validate='one_to_one')
    n=(ms<=(limit-d.offline_ms.to_numpy()[:,None])).sum(1)
    y=(v<=t.fopt.to_numpy()[:,None]+.1*t.init_error.to_numpy()[:,None])&(ms<=(limit-d.offline_ms.to_numpy()[:,None]))
    valid=d.completed.notna()
    np.testing.assert_array_equal(n[valid],d.completed[valid])
    np.testing.assert_array_equal(((n>=20)&y.any(1))[valid],d.success[valid])
    for m in (['Direct','Gain','Interp','FullRank','GainPerm','OCO'] if not uses else ['Gain','Interp','FullRank','GainPerm','OCO']):
        for ctrl in ['OCO','Rank']:
            if ctrl==m:continue
            u=g.groupby(['fid','method']).success.mean().unstack()
            tests.append([f'wall{int(limit)}_{int(uses)}',m,ctrl,*ci(100*(u[m]-u[ctrl])),*[np.nan]*6])
g=pd.DataFrame(rows,columns='panel method n hits pct lo hi calls residual'.split());g.to_csv('summary.csv',index=False)
q=pd.DataFrame(tests,columns='panel method ctrl pp low high call_d call_low call_high err_d err_low err_high'.split());q.to_csv('effects.csv',index=False)
print(g.iloc[:16].round(4).to_string(index=False))
print(q[(~q.panel.str.startswith('wall'))|((q.method=='Direct')&(q.ctrl=='OCO'))].iloc[:,:6].round(3).to_string(index=False))
print('All 44,280 OCO fixed-budget sequences verified incl. extra panels. All 3,024 clock paths checked.')
print('25ms cap',tt.query('limit_ms==25 and uses==0 and completed==1200').method.value_counts())
print('replay',read('replay').groupby('method')[['gain','hit','eff_n']].mean())
