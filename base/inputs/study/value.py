from external_check import *
from scipy.special import softmax
from scipy.stats import rankdata
N=20
from move import Move,policy
from core import OCO,Budget,TRAIN,problem
def phi(X,f,old,p,remaining):
    n,d=X.shape
    r=(rankdata(f)-1)/(n-1)
    g=(f-f.min())/max(np.ptp(f),1.e-20)
    center=X.mean(0);Z=X-center
    scale=max(1e-12,float(np.sqrt((Z*Z).sum()/n)))
    G=(Z@Z.T)/scale**2
    norm=np.sqrt(np.maximum(np.diag(G),0.))
    dist=np.sqrt(np.maximum(norm[:,None]**2+norm[None,:]**2-2*G,0))
    one=np.ones_like(G)
    def pair(z):return one*z[:,None],one*z[None,:]
    i,j=pair(r);a,b=pair(g);q,w=pair(norm)
    v=[one,i,j,i**2,j**2,i*j,a,b,a*b,j*b,np.exp(-8*j),np.eye(n),q,w,q*w,G,dist,dist**2,j*dist,b*dist,G*j]
    # Let the same candidate be scored differently as the search progresses.
    for t in (p,np.log(d)/3,np.tanh(remaining/(n*d)),np.tanh(scale/np.sqrt(d))):
        v.extend([t*one,t*j,t*b,t*dist,t*G])
    base=len(v)
    if old is None:v+=[np.zeros_like(G)]*9
    else:
        xo,fo=old
        u=np.tanh((fo-f)/(np.std(f)+np.std(fo)+1.e-12))
        change=(rankdata(fo)-rankdata(f))/(n-1.)
        vec=X-xo
        b1,b2=pair(u);l1,l2=pair(change)
        v.extend([b1,b2,l1,l2,b2*j,l2*j,b2*dist,np.tanh((vec@Z.T)/(scale**2)),np.tanh(np.linalg.norm(vec,axis=1)[None,:]/scale)*one])
    return np.stack(v,axis=-1),base
class Agent(Move):
    def _ocf(self,i,X):
        p=i/self.n;n,d=X.shape
        f=np.array([self.seen[z.tobytes()] for z in X])
        rem=self.total-len(self.scores)
        if self.kind=='Rank':att=policy(X,f,p,'Rank')
        else:
            features,self.cut=phi(X,f,self.last,p,rem)
            if self.kind=='Sample':
                sel=self.rand.integers(0,n,n);att=np.eye(n)[sel]
                self.store.append((len(self.scores),features[np.arange(n),sel],f.copy(),self.epoch))
            else:
                h=np.clip((rem/n-1)/d,0.,1.)
                if self.kind=='One':h=0.
                if self.kind=='Three':h=1.
                if self.kind=='NoPast':features=features[:,:,:self.cut]
                sc=features@(self.w[:,0]*(1-h)+self.w[:,1]*h)
                # Same scale for all heads; a uniform score yields a uniform distribution.
                diff=sc-sc.mean(1,keepdims=True)
                att=softmax(2.*diff/(sc.std(1,keepdims=True)+1e-8),axis=1)
        self.last=(X.copy(),f)
        a,b,c=self.tune;self.before=X.copy()
        sigma=np.maximum(X.std(0),1e-10*(self.ub-self.lb))
        self.radius=2.5*sigma
        self.step=X+a*(att@X-X)+c*(1.-.8*p**2)*sigma*self.rng.standard_normal(X.shape)
        self.b=b
        return OCO._ocf(self,i,X)
import move
key='        if stag >= self.stag_thr:'
assert move.src.count(key)==1
ss=move.src.replace(key,key+'\n            self.last=None\n            self.epoch+=1')
ns={};exec(compile(ss,'<agent>','exec'),dict(vars(move.mod)),ns)
Agent.optimize=ns['optimize']
def play(m,fun,d,s,B,w=None,end=None):
    seen={};val=[];pts=[];end=B if end is None else end
    def objective(x):
        if len(val)==end:raise Budget
        y=fun(x);seen[x.tobytes()]=y;val.append(y);pts.append(x.copy());return y
    opt=Agent(objective,d,(-5.,5.),pop_size=N,iters=B//N-1,seed=s)
    opt.seen=seen;opt.kind=m;opt.total=B;opt.scores=val;opt.last=None
    opt.w=w;opt.tune=api.params;opt.rng=np.random.default_rng(s+80000000);opt.rand=np.random.default_rng(s+88000000)
    opt.store=[];opt.epoch=0
    try:opt.optimize()
    except Budget:pass
    assert len(val)==end
    return np.asarray(val),np.asarray(pts),opt
