from retune_check import *
for l in open('cross.sha256'):
 h,p=l.split();assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
ans=[]
for b in (300,1200):
 x=T(f'cross{b}');y=T(f'retune{b}')
 assert x[['seed','method','init_error']].equals(y[['seed','method','init_error']])
 e=np.load(f'cross{b}.npz')['best_error']
 assert e.shape==(4320,b) and (np.diff(e,axis=1)<=0.).all() and (e>=0).all() and np.isfinite(e).all()
 assert np.array_equal(e[:,19],x.init_error) and np.array_equal(e[:,-1]/e[:,19],x.residual) and np.array_equal(x.residual<=.1,x.success)
 assert np.array_equal(x.calls,np.where(x.success,(e/e[:,19,None]<=.1).argmax(1)+1,b))
 z=pd.concat([x,y]); assert z.groupby(['seed','method']).idx.sum().eq(14).all()
 for k,a in z.groupby('idx'):
    q=a.groupby(['fid','method']).success.mean().unstack()
    for m,u in a.groupby('method'):
        dif=(q.Direct-q[m]).to_numpy();assert len(dif)==24
        ans.append([b,grid[k][0],m,u.success.sum(),u.success.mean(),u.calls.mean(),u.residual.mean(),dif.mean(),*np.percentile(dif[idx].mean(1),[2.5,97.5])])
s=pd.DataFrame(ans,columns='budget alpha method hits success calls residual difference low high'.split())
print(s.round(6).to_string(index=False));s.to_csv('alpha_summary.csv',index=False)
