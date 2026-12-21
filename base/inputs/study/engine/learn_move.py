"""Supervised candidate-selection attention. Train only on old training trajectories."""
from core import *
from scipy.special import softmax
def reconstruct(z):
    d=round(30*z[0,34])
    return 10*z[:,:d]/np.sqrt(30/d)
def features(x,f,p):
    # Scalar token features and a shared equivariant coordinate block.
    n,d=x.shape
    u=x-x.mean(0)
    r2=np.sum(u*u,1)
    g=u/np.sqrt(r2.mean()+1.e-25)
    _,inv,counts=np.unique(f,return_inverse=True,return_counts=True)
    rank=(counts.cumsum()-.5*(counts+1))[inv]/(n-1)
    y=(f-f.min())/max(1e-18,float(f.max()-f.min()))
    norm=np.sqrt(np.sum(g*g,1))
    v=np.empty((n,10))
    v[:,0]=1;v[:,1]=2*rank-1;v[:,2]=rank**2;v[:,3]=np.exp(-8*rank)
    v[:,4]=2*y-1;v[:,5]=np.sqrt(y)
    v[:,6]=np.tanh(norm-1);v[:,7]=np.tanh(norm**2-1)
    v[:,8]=p;v[:,9]=np.log(d)/np.log(30.)
    return v,np.clip(g@g.T,-20,20)
def attention(w,v,gram):
    q=v@w['Q'];k=v@w['K']
    logits=(q@k.swapaxes(-1,-2))/np.sqrt(8)+w['geom'][0]*gram
    a=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def targets():
    st=np.load('states.npz')
    out=[]
    for z,group,p in zip(st['z'],st['group'],st['p']):
        x=reconstruct(z)
        obj=problem(TRAIN[group//10000],x.shape[1],100000+int(group))
        pairs=.35*x[:,None,:]+.65*x[None,:,:]
        loss=np.asarray([obj(a) for a in pairs.reshape(-1,x.shape[1])]).reshape((len(x),len(x)))
        v,g=features(x,np.diagonal(loss),p)
        pref=softmax(-8.*(rankdata(loss,axis=1)-1)/(len(x)-1),axis=1)
        out.append((v,g,pref))
    v,g,t=map(np.asarray,zip(*out))
    return v,g,t,st['validation']
def grad(w,x,d,t):
    a=attention(w,x,d)
    f=-(t*np.log(a+1e-30)).sum(-1).mean()
    g=(a-t)/(x.shape[0]*x.shape[1])
    q=x@w['Q'];k=x@w['K']
    def pr(v):return (x.swapaxes(1,2)@v).sum(0)/np.sqrt(8.)
    return f,dict(Q=pr(g@k),K=pr(g.swapaxes(1,2)@q),geom=np.array([(g*d).sum()]))
def main():
    start=time.perf_counter()
    x,d,t,test=targets()
    print('Offline evaluations',t.size,'train states',sum(~test),'validation states',sum(test),flush=True)
    rng=np.random.default_rng(9217)
    w=dict(Q=rng.normal(size=(10,8))*.32,K=rng.normal(size=(10,8))*.32,geom=np.zeros(1))
    b=(x[:19],d[:19],t[:19])
    for key in w:
        u=rng.normal(size=w[key].shape)
        h=1e-5;_,gs=grad(w,*b)
        w[key]+=h*u;hi=grad(w,*b)[0]
        w[key]-=2*h*u;lo=grad(w,*b)[0];w[key]+=h*u
        assert abs((hi-lo)/(2*h)-(gs[key]*u).sum())<1.e-7
    perm=rng.permutation(x.shape[1])
    np.testing.assert_allclose(attention(w,b[0],b[1])[:,perm][:,:,perm],attention(w,b[0][:,perm],b[1][:,perm][:,:,perm]),atol=1.e-10)
    print('Gradient and equivariance checks passed.')
    ind=np.where(~test)[0];a={k:np.zeros_like(v) for k,v in w.items()};b={k:v.copy() for k,v in a.items()}
    history=[];best=np.inf;s=0
    for epoch in range(1,41):
        order=rng.permutation(ind)
        for i in range(0,len(order),64):
            idx=order[i:i+64]
            loss,gs=grad(w,x[idx],d[idx],t[idx])
            s+=1
            for key in w:
                a[key]=.9*a[key]+.1*gs[key];b[key]=.999*b[key]+.001*gs[key]**2
                w[key]-=.009*(a[key]/(1-.9**s))/(np.sqrt(b[key]/(1-.999**s))+1.e-8)
        val=grad(w,x[test],d[test],t[test])[0]
        aa=attention(w,x[test],d[test])
        acc=(aa.argmax(2)==t[test].argmax(2)).mean()
        history.append(dict(epoch=epoch,loss=val,top1=acc,geom=w['geom'][0]))
        if val<best:
            best=val;np.savez('direct.npz',**w);record=history[-1]
    write_csv('move_train.csv',history)
    print('best validation',record)
    print('best-fitness-only top1',np.mean(x[test,:,1].argmin(1)[:,None]==t[test].argmax(2)))
    print('seconds',time.perf_counter()-start)
if __name__=='__main__':main()
