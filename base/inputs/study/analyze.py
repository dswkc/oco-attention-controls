from pathlib import Path
import numpy as np,pandas as pd,os,hashlib
from scipy.stats import rankdata
os.chdir(Path(__file__).parent)
for fn in ['inputs.sha256','design.sha256','posthoc.sha256']:
 for line in Path(fn).read_text().splitlines():
    h,p=line.split()
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
idx=np.random.default_rng(20261221).integers(0,24,(10000,24))
def ci(z):
    q=np.array(z);assert q.size==24
    return [q.mean(),*np.percentile(q[idx].mean(axis=1),[2.5,97.5])]
stats=[];pairs=[];previous=None;byfid=[];bydim=[];paths=[];changes=[];repstats=[]
for b in (300,1200):
 t=pd.read_csv(f'results{b}.csv',float_precision='round_trip')
 e=np.load(f'curves{b}.npz')['best_error']
 keys=['fid','d','instance','rep']
 assert e.shape==(16200,b) and len(t)==16200 and np.isfinite(e).all()
 assert not t.duplicated(keys+['method']).any()
 assert t.groupby(keys).size().eq(15).all() and t.groupby('method').size().eq(1080).all()
 assert t.groupby(keys)[['seed','fopt','init_error']].nunique().eq(1).all().all() and t.seed.nunique()==1080
 assert (np.diff(e,axis=1)<=0.).all() and (e>=0).all() and t.instance.between(16,20).all()
 assert np.array_equal(e[:,19],t.init_error) and np.array_equal(e[:,-1],t.final_error)
 assert (t.neval<=b).all() and (t.neval>=20).all()
 y=e/e[:,19,None];assert np.array_equal(y[:,-1],t.residual)
 assert np.array_equal(t.calls,np.where((y<=.1).any(axis=1),(y<=.1).argmax(axis=1)+1,b))
 assert np.array_equal(t.success,(y[:,-1]<=.1).astype(int))
 if previous is not None:assert np.array_equal(e[:,:20],previous)
 previous=e[:,:20]
 t['p50']=t.residual<=.5;t['p99']=t.residual<=.01
 t['auc']=y[:,19:].mean(1)
 cols=['success','residual','calls','ms','neval','p50','p99','auc']
 for m,g in t.groupby('method'):
    for j in np.arange(19,b,5).tolist()+[b-1]:
        v=y[g.index,j];paths.append([b,m,j+1,(v<=.1).mean(),v.mean()])
 s=t.groupby('method')[cols].mean().reset_index()
 s['budget']=b;s['hits']=t.groupby('method').success.sum().values
 stats.append(s)
 f=t.groupby(['fid','task','method'])[cols].mean().reset_index();f['budget']=b;byfid.append(f)
 bydim.append(t.groupby(['budget','d','method'])[cols].mean().reset_index())
 repstats.append(t.groupby(['budget','rep','method'])[cols].mean().reset_index())
 for u,v in [('Direct',x) for x in s.method if x!='Direct']+[('History','Shuffled'),('History','Present'),('History','Rank'),('Rank','OCO'),('Rank','CMAES_auto'),('Budget','Rank'),('Hybrid','Self')]:
    z=t.pivot(index=keys,columns='method',values='success');diff=z[u]-z[v]
    changes.append([b,u,v,sum(diff>0),sum(diff<0),sum((z[u]==1)&(z[v]==1)),sum((z[u]==0)&(z[v]==0))])
    for c in cols:
        z=f.pivot(index='fid',columns='method',values=c)
        dif=(z[u]-z[v]).values
        pairs.append([b,u,v,c,*ci(dif),(dif>1e-14).sum(),(dif<-1e-14).sum()])
D=pd.DataFrame(pairs,columns='budget method base metric diff lo hi larger smaller'.split());D.to_csv('paired.csv',index=False)
for v,n in [(stats,'summary'),(byfid,'function'),(bydim,'dimension'),(repstats,'repeat')]:pd.concat(v).to_csv(n+'.csv',index=False)
pd.DataFrame(changes,columns='budget method base first_only second_only both neither'.split()).to_csv('discordant.csv',index=False)
pd.DataFrame(paths,columns='budget method calls success residual'.split()).drop_duplicates().to_csv('path.csv',index=False)
print(D[(D.metric=='success')].round(5).to_string(index=False))
p=pd.read_csv('states300.csv')
assert p.equals(pd.read_csv('states1200.csv'))
W=np.load('first.npz');F=W['cost'];v=W['initial']
assert F.shape==(1080,2,20,20) and np.isfinite(F).all()
z=t[t.method=='Direct'].set_index('seed').loc[p.seed];opt=z.fopt.values;scale=z.init_error.values
assert np.allclose(v.min(1)-opt,scale)
for mode,A in zip(['bare','full'],F.transpose(1,0,2,3)):
 rank=(rankdata(A,axis=2)-1)/19
 r=rank.diagonal(axis1=1,axis2=2).mean(1)
 p[mode+'_midrank']=r
 alt=[];diag=[]
 for seed,h,start,o in zip(p.seed,A,scale,opt):
    perm=np.random.default_rng(int(seed)+70000).random((256,20)).argsort(axis=1)
    alt.append(np.minimum(1.,(h[np.arange(20),perm].min(1)-o)/start).mean())
    diag.append(min(1.,(np.diag(h).min()-o)/start))
 p[mode+'_diag']=diag;p[mode+'_perm']=alt;p[mode+'_diff']=np.array(diag)-alt
p.to_csv('probes.csv',index=False)
Z=pd.DataFrame([[c,*ci(p.groupby('fid')[c].mean()),p[c].median()] for c in p.columns[5:]],columns=['measure','mean','lo','hi','median'])
Z.to_csv('probe_summary.csv',index=False);print(Z.round(6).to_string(index=False))
a=pd.read_csv('results300.csv');r=np.load('curves300.npz')['best_error'];ix=a[a.method=='Direct'].set_index('seed',drop=False).loc[p.seed].seed
assert np.array_equal(p.seed,ix);ii=a.index[a.method=='Direct'];assert np.allclose(r[ii,39]/r[ii,19],p.full_diag)
print('All checks passed')
