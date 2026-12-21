from experiment import *
df=pd.read_csv('features.csv').sort_values(['string','mark','channel'])
assert len(df)==144 and not df.duplicated(['string','mark','channel']).any()
D=df[['h'+str(k) for k in range(1,13)]].to_numpy().reshape(6,8,3,12)
k=np.arange(1.,13.);sensor=np.sin(np.array([160.,102.,43.25])[:,None]*k*np.pi/652.)/k
def predict(mm):
    q=np.abs(np.sin(mm[...,None,None]*k*np.pi/652.)*sensor)
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1.e-14)
def task(job):
    j,r,b=job;s=13210000+j*1000+r
    ix=np.random.default_rng(349+j).permutation(8);A=D[j,ix];truth=30.+20*ix
    xx=np.random.RandomState(s).rand(N,8)*10.-5.
    rows=[];cost=[];init=None
    for m in ['OCO','Direct','Permuted','Shared','Rank','CMAES_auto','LSHADE']:
        points=[];vals=[]
        def f(z):
            mm=27+15.3*(np.clip(z,-5.,5.)+5.)
            points.append(mm);v=float(((predict(mm)-A)**2).sum()/24);vals.append(v);return v
        rng=np.random.default_rng(s+49000000)
        def new(X,f,p,kind):
            if kind=='Permuted':return base(X,f,p,'Direct')[rng.permutation(N)]
            return base(X,f,p,kind)
        move.policy=new
        if m in ('CMAES_auto','LSHADE'):v=external(m,f,xx,s,b)
        else:v=move.one(m,f,8,s,api.params,budget=b)[0]
        assert np.array_equal(v,vals) and len(v)<=b
        if init is None:init=v[:20].copy()
        assert np.array_equal(v[:20],init)
        assert np.allclose(points[:20],27+15.3*(xx+5))
        sol=points[np.argmin(v)]
        rows.append([j+1,r,s,b,m,len(v),min(v),abs(sol-truth).mean(),*sol[ix.argsort()]])
        cost.append(np.pad(v,(0,b-len(v)),mode='edge'))
    return rows,cost
if __name__=='__main__':
    jobs=[(j,r,b) for j in range(6) for r in range(20) for b in (300,1200)]
    with Pool(6) as pool:a=pool.map(task,jobs)
    df=pd.DataFrame([w for u,_ in a for w in u],columns='string rep seed budget method neval loss mae'.split()+['mm'+str(i+1) for i in range(8)])
    df.to_csv('transfer.csv',index=False)
    np.savez_compressed('transfer.npz',**{'calls'+str(b):np.vstack([v for (_,v),t in zip(a,jobs) if t[-1]==b]) for b in (300,1200)})
    grid=np.arange(27.,181.);mse=((predict(grid)[None,None]-D[:,:,None])**2).sum(axis=(-1,-2))/3
    est=grid[mse.argmin(2)];er=np.abs(est-np.arange(30,171,20))
    pd.DataFrame({'string':np.repeat(np.arange(1,7),8),'label_mm':np.tile(np.arange(30,171,20),6),'grid_mm':est.ravel(),'loss':mse.min(2).ravel(),'mae':er.ravel()}).to_csv('grid.csv',index=False)
    print('grid',er.mean(),mse.min(2).mean());print(df.groupby(['budget','method'])[['mae','loss']].mean())
