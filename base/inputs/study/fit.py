from value import *
def gen(item):
    j,d,k=item;code=j*100000+d*100+k
    fun=problem(TRAIN[j],d,9000000+code)
    b=300 if k%2==0 else 600
    scores,_,a=play('Sample',lambda z:fun(np.clip(z,-5,5)),d,14000000+code,b)
    xs=[];ys=[]
    for u,(start,q,old,epoch) in enumerate(a.store[:-2]):
        last=a.store[u+2]
        if last[3]!=epoch or last[0]!=start+2*N or start+3*N>b:continue
        y=scores[start:start+3*N].reshape(3,N)
        den=max(np.ptp(old),1e-18)
        z=np.clip((old-np.minimum.accumulate(y,axis=0))/den,-1,1)
        xs.append(q);ys.append(np.stack([z[0],z[2]/3],1))
    return np.vstack(xs),np.vstack(ys),a.cut,code,b,int(k>=14)
def train(X,Y,val):
    I=np.eye(X.shape[1]);I[0,0]=0
    z=X[~val];target=Y[~val]
    w=np.linalg.solve(z.T@z+.001*len(z)*I,z.T@target)
    pred=X[val]@w
    quality=1-((Y[val]-pred)**2).mean(0)/Y[val].var(0)
    print('matrix',w.shape,'R2',quality)
    return w
if __name__=='__main__':
    jobs=[(j,d,k) for j in range(len(TRAIN)) for d in [5,10,20] for k in range(18)]
    with Pool(6) as pool:r=pool.map(gen,jobs)
    x=np.vstack([u[0] for u in r]);y=np.vstack([u[1] for u in r]);cut=r[0][2]
    group=np.concatenate([np.full(len(u[0]),u[3]) for u in r]);val=group%100>=14
    assert np.isfinite(x).all() and np.isfinite(y).all() and not set(group[val])&set(group[~val])
    print('trajectories',len(jobs),'offline evaluations',sum(t[4] for t in r),'examples',len(x),'fit',sum(~val),'validation',sum(val))
    a=train(x,y,val);b=train(x[:,:cut],y,val)
    np.savez('coeff.npz',full=a,nohist=b)
    pd.DataFrame({'group':[u[3] for u in r],'cost':[u[4] for u in r],'validation':[u[5] for u in r],'examples':[len(u[0]) for u in r]}).to_csv('train_groups.csv',index=False)
