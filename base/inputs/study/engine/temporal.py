"""One causal temporal attention head, then one spatial head. H=5 includes now."""
from eval_move import *
H=5
def snapshots(hist,mode='History',rng=None):
    # Newest first. All covariates are computed independently for each past observation
    # relative to now. No timestamps enter except the fixed slot features added below.
    x,f,v=hist[0]
    n,d=x.shape
    L=len(hist)
    seq=hist
    if mode=='Shuffled' and L>2:
        seq=[hist[0]]+[hist[j] for j in (1+rng.permutation(L-1))]
    if mode=='Present':seq=[hist[0]]*L
    xs=np.stack([r[0] for r in seq],1)
    fs=np.stack([r[1] for r in seq],1)
    vs=np.stack([r[2] for r in seq],1)
    rel=xs-xs.mean(0)
    disp=xs-x[:,None,:]
    scale=np.sqrt((rel*rel).sum(-1).mean(0)+1e-24)
    dist=np.sqrt((disp*disp).sum(-1))
    # Gain, direction of travel relative to current population, distance and gain per step.
    gain=(fs-f[:,None])/(fs.std(0)+fs[:,0].std()+1e-18)
    delta=dist/(scale[0]+scale)
    align=(rel[:,0:1]*disp).sum(-1)/(scale[0]*(dist+1e-12))
    t=np.zeros((n,H,13))
    t[:,:L,:6]=vs[:,:,[1,3,4,5,6,7]]
    t[:,:L,6]=np.tanh(gain)
    t[:,:L,7]=np.tanh(delta)
    t[:,:L,8]=np.tanh(align)
    t[:,:L,9]=np.tanh(gain/(delta+.1))
    t[:,:,10]=np.arange(H)/4.
    t[:,:,11]=np.arange(H)==0
    t[:,:L,12]=1.  # constant and padding mask
    return t

def init(seed):
    rng=np.random.default_rng(seed)
    def mat(a,b):return rng.normal(size=(a,b))*.25
    return dict(tq=mat(10,4),tk=mat(13,4),tv=mat(13,6),Q=mat(16,8),K=mat(16,8),geom=np.zeros(1))
def net(w,v,g,t,cache=False):
    q=v@w['tq'];k=t@w['tk'];value=t@w['tv']
    logits=(q[...,None,:]*k).sum(-1)*.5
    logits=np.where(t[...,12]>0,logits,-1e9)
    weights=np.exp(logits-logits.max(-1,keepdims=True));weights/=weights.sum(-1,keepdims=True)
    embed=np.tanh((weights[...,None]*value).sum(-2))
    h=np.concatenate((v,embed),axis=-1)
    a=attention(w,h,g)
    if cache:return a,(q,k,value,weights,embed,h)
    return a
def deriv(w,v,g,t,y):
    a,(q,k,value,weights,e,h)=net(w,v,g,t,True)
    loss=-(y*np.log(a+1e-30)).sum(-1).mean()
    diff=(a-y)/(v.shape[0]*v.shape[1])
    def pair(u,r):return u.reshape(-1,u.shape[-1]).T@r.reshape(-1,r.shape[-1])
    dq=(diff@(h@w['K']))/np.sqrt(8)
    dk=(diff.swapaxes(-1,-2)@(h@w['Q']))/np.sqrt(8)
    grads={'Q':pair(h,dq),'K':pair(h,dk),'geom':np.array([(diff*g).sum()])}
    de=(dq@w['Q'].T+dk@w['K'].T)[...,10:]*(1-e*e)
    grads['tv']=pair(t,de[...,None,:]*weights[...,None])
    dw=(de[...,None,:]*value).sum(-1)
    dl=.5*weights*(dw-(weights*dw).sum(-1,keepdims=True))
    grads['tq']=pair(v,(dl[...,None]*k).sum(-2))
    grads['tk']=pair(t,dl[...,None]*q[...,None,:])
    return loss,grads
class Clocked(Move):
    def _ocf(self,i,X):
        p=i/self.n
        f=np.asarray([self.seen[v.tobytes()] for v in X])
        v,g=features(X,f,p)
        self.hist=[(X.copy(),f,v)]+self.hist[:H-1]
        if self.kind=='Collect':
            if i in (0,2,6,12,20):
                pts=.35*X[:,None,:]+.65*X[None,:,:]
                lab=np.asarray([self.label(z) for z in pts.reshape(-1,X.shape[1])]).reshape((len(X),len(X)))
                pref=softmax(-8.*(rankdata(lab,axis=1)-1)/(len(X)-1),axis=1)
                self.data.append((v,g,snapshots(self.hist),snapshots(self.hist,'Present'),pref,i))
            self.kind='Direct'
            base=super()._ocf(i,X)
            self.kind='Collect'
            return base
        att=net(self.weights,v,g,snapshots(self.hist,self.kind,self.prng))
        a,b,c=self.tune
        self.before=X.copy()
        sigma=np.maximum(X.std(0),1e-10*(self.ub-self.lb))
        self.radius=2.5*sigma
        self.step=X+a*(att@X-X)+c*(1.-.8*p**2)*sigma*self.rng.standard_normal(X.shape)
        self.b=b
        return OCO._ocf(self,i,X)
# Same verified movement-hook source as in move.py. Reset the temporal window after a restart.
reset='        if stag >= self.stag_thr:'
assert src.count(reset)==1
alt=src.replace(reset,reset+'\n            self.hist=[]')
ns2={};exec(compile(alt,'<reset_history>','exec'),dict(vars(mod)),ns2)
Clocked.optimize=ns2['optimize']
