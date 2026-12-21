"""One-head scaled dot-product self-attention, no positional encoding.
A tiny numpy training implementation including a finite-difference gradient test.
"""
from core import *
from scipy.special import expit
def init(seed=716):
    rng=np.random.default_rng(seed)
    def mat(a,b):return rng.normal(size=(a,b))/np.sqrt(a)
    return dict(Q=mat(36,8),K=mat(36,8),V=mat(36,8),W=mat(8,12),R=mat(36,12),out=mat(12,1),gate=np.array([-1.,0.]))
def forward(w,z,dist,p,train=False):
    # z is (batch, population, 36) or (population,36) for one evaluation
    q=z@w['Q'];k=z@w['K'];v=z@w['V']
    score=(q@k.swapaxes(-1,-2))/np.sqrt(8.)
    if dist is not None:
        lam=48.*expit(w['gate'][0]+w['gate'][1]*(2*p-1))
        score-=np.asarray(lam)[...,None,None]*dist
    a=np.exp(score-score.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
    h=a@v
    y=np.tanh(h@w['W']+z@w['R'])
    logit=(y.mean(-2)@w['out'])[...,0]
    if train:return logit,(q,k,v,a,h,y)
    return expit(logit)
def lossgrad(w,z,dist,p,t):
    l,(q,k,v,a,h,y)=forward(w,z,dist,p,True)
    loss=np.mean(np.logaddexp(0.,l)-t*l)
    dl=(expit(l)-t)/len(l)
    def pair(b,c):return b.reshape(-1,b.shape[-1]).T@c.reshape(-1,c.shape[-1])
    g={'out':y.mean(1).T@dl[:,None]}
    dy=dl[:,None,None]*w['out'].T*(1-y*y)/z.shape[1]
    g['W']=pair(h,dy);g['R']=pair(z,dy)
    dh=dy@w['W'].T
    da=dh@v.swapaxes(-1,-2)
    ds=a*(da-(da*a).sum(-1,keepdims=True))
    g['V']=pair(z,a.swapaxes(-1,-2)@dh)
    g['Q']=pair(z,ds@k/np.sqrt(8.))
    g['K']=pair(z,ds.swapaxes(-1,-2)@q/np.sqrt(8.))
    if dist is None:g['gate']=np.zeros(2)
    else:
        t1=2*p-1
        s=expit(w['gate'][0]+w['gate'][1]*t1)
        dr=-(ds*dist).sum((1,2))*48*s*(1-s)
        g['gate']=np.array([dr.sum(),dr@t1])
    return loss,g
def infer(w,hybrid,X,f,lb,ub,p):
    z=encode(X,f,lb,ub,p)
    return float(forward(w,z,d2mat(X,lb,ub) if hybrid else None,p))
def check(z,dist,p,t):
    for d in [None,dist]:
        w=init();_,grad=lossgrad(w,z,d,p,t)
        rng=np.random.default_rng(128);h=1e-5
        for key in w:
            dw=rng.normal(size=w[key].shape)
            w[key]+=h*dw;u=lossgrad(w,z,d,p,t)[0]
            w[key]-=2*h*dw;v=lossgrad(w,z,d,p,t)[0]
            w[key]+=h*dw
            assert np.isclose((u-v)/(2*h),(grad[key]*dw).sum(),atol=1.e-7),key
        order=rng.permutation(z.shape[1]);dd=None if d is None else d[:,order][:,:,order]
        assert np.allclose(forward(w,z,d,p),forward(w,z[:,order],dd,p),atol=1e-12,rtol=0.)
    print('Finite differences and permutation invariance OK')
def fit(name,ds):
    start=time.perf_counter()
    z=ds['z'];dist=ds['dist'];p=ds['p']
    a=ds['end0'];b=ds['end1'];val=ds['validation']
    t=(b<a).astype(float)
    tr=np.where((b!=a)&~val)[0];va=np.where((b!=a)&val)[0]
    assert set(ds['group'][tr]).isdisjoint(ds['group'][va])
    hybrid=name=='Hybrid'
    def pack(i):return (z[i],dist[i] if hybrid else None,p[i])
    w=init();rng=np.random.default_rng(103)
    m={k:np.zeros_like(v) for k,v in w.items()};s={k:v.copy() for k,v in m.items()};step=0
    best=float('inf');history=[]
    for epoch in range(1,41):
        order=rng.permutation(tr)
        for j in range(0,len(order),64):
            i=order[j:j+64]
            loss,grad=lossgrad(w,*pack(i),t[i])
            step+=1
            for k in w:
                m[k]=.9*m[k]+.1*grad[k];s[k]=.999*s[k]+.001*grad[k]**2
                w[k]-=.004*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.999**step))+1.e-8)
        l=forward(w,*pack(va),train=True)[0]
        v=float(np.mean(np.logaddexp(0.,l)-t[va]*l))
        r=dict(method=name,epoch=epoch,validation_loss=v,accuracy=np.mean((l>=0)==t[va]),mean_g=expit(l).mean(),sd_g=expit(l).std(),lambda_start=48*expit(w['gate'][0]-w['gate'][1]) if hybrid else 0.,lambda_end=48*expit(w['gate'][0]+w['gate'][1]) if hybrid else 0.)
        history.append(r)
        if v<best:
            best=v;record=r;np.savez(name+'.npz',**w)
    print('seconds',name,time.perf_counter()-start,'best checkpoint',record)
    return history
if __name__=='__main__':
    data=dict(np.load('states.npz'))
    check(data['z'][:24],data['dist'][:24],data['p'][:24],(data['end1'][:24]<data['end0'][:24]).astype(float))
    hist=fit('Self',data)+fit('Hybrid',data)
    write_csv('training_log.csv',hist)
