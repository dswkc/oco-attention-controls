from common import *
from scipy.stats import rankdata
from scipy.special import softmax
import json
class End(Exception):pass
n=12
class Observe(move.Move):
 def _ocf(self,i,X):
    self.take=i in (0,2,4,6);self.i=i;self.jj=[]
    if self.take:
        ff=np.array([self.seen[z.tobytes()] for z in X])
        self.rec=[i,X.copy(),ff,min(self.values),base_policy(X,ff,i/self.n,'Rank')@X,len(self.values)]
    return super()._ocf(i,X)
 def mix(self,j,proposal):
    v=super().mix(j,proposal)
    if self.take:
        self.jj.append(v.copy())
        if j==n-1:self.log.append(self.rec+[np.array(self.jj)])
    return v
def collect():
 rows=[];cost=0;summary=[]
 for g,name in enumerate(TRAIN):
  for d in [3,6,12,24]:
   for k in range(30):
    seed=244000000+g*100000+d*100+k
    obj=problem(name,d,seed);seen={};v=[];pts=[]
    def f(x):
        if len(a.log)==4 and len(v)==a.log[-1][5]+n:raise End
        y=obj(np.clip(x,-5,5));seen[x.tobytes()]=y;v.append(y);pts.append(x.copy());return y
    a=Observe(f,d,(-5.,5.),pop_size=n,iters=14,seed=seed+2000000)
    a.log=[];a.values=v;a.seen=seen;a.kind='Rank';a.tune=(alpha,b,c);a.rng=np.random.default_rng(seed+82000000)
    try:a.optimize()
    except End:pass
    assert len(a.log)==4
    cost+=len(v)
    for i,X,ff,inc,C,ix,raw in a.log:
        np.testing.assert_array_equal(np.clip(raw,-5,5),np.array(pts[ix:ix+n]))
        assert inc==min(v[:ix])
        V,G=lm.features(X,ff,i/14)
        rows.append((g,d,k,seed,i,X,inc,C,raw,V,G,obj))
    summary.append([name,d,k,seed,k>=24,len(v)])
 return rows,cost,summary
def teach(rows,full):
 labels=[];errs=[]
 for g,d,k,seed,i,X,inc,C,raw,V,G,obj in rows:
    y=raw[:,None,:]+alpha*(X[None,:,:]-C[:,None,:]) if full else (1-alpha)*X[:,None,:]+alpha*X[None,:,:]
    y=np.clip(y,-5,5)
    F=np.array([obj(z) for z in y.reshape(n*n,d)]).reshape(n,n)
    labels.append(F)
 return np.stack(labels)
def rankteacher(f):
 return softmax(-8*(rankdata(f,axis=2)-1)/(n-1),axis=2)
def gen():
 t=tstamp();rows,cost,summary=collect()
 x=np.stack([r[9] for r in rows]);g=np.stack([r[10] for r in rows]);val=np.array([r[2]>=24 for r in rows]);inc=np.array([r[6] for r in rows])
 tc=tstamp()-t;t=tstamp();F0=teach(rows,False);t0=rankteacher(F0);ti=tstamp()-t
 t=tstamp();F1=teach(rows,True);tf=tstamp()-t
 t=tstamp();t1=rankteacher(F1);tr=tstamp()-t
 t=tstamp();gain=np.maximum(0,inc[:,None,None]-F1);gt=gain/np.maximum(gain.sum(2,keepdims=True),1.e-300);tg=tstamp()-t
 keep=(gt.sum(2)>0);assert keep.sum()>0 and np.isfinite(gt).all()
 np.testing.assert_allclose(gt.sum(2)[keep],1)
 assert not set(r[3] for r in rows if r[2]<24)&set(r[3] for r in rows if r[2]>=24)
 pd.DataFrame(summary,columns='family dim trial seed validation calls'.split()).to_csv('teacher.csv',index=False)
 def pad(i):return np.array([np.pad(r[i],((0,0),(0,24-r[1]))) for r in rows])
 np.savez_compressed('labels.npz',V=x,G=g,valid=val,best=inc,F0=F0,F1=F1,coords=pad(5),centers=pad(7),raw=pad(8),sweep=[r[4] for r in rows])
 stats=dict(states=len(x),training_states=int(sum(~val)),validation_states=int(sum(val)),active_train=int(keep[~val].sum()),active_test=int(keep[val].sum()),collection_calls=cost,calls_per_arm=int(F0.size),collection_s=tc,interp_s=ti,full_s=tf,fullrank_extra_s=tr,gain_extra_s=tg)
 print(stats,flush=True)
 Path('cost.json').write_text(json.dumps(stats,indent=2))
 return x,g,val,{'Interp':t0,'FullRank':t1,'Gain':gt},dict(Interp=tc+ti,FullRank=tc+tf+tr,Gain=tc+tf+tg)
def evaluate(w,x,g,t):
 A=lm.attention(w,x,g);M=t.sum(-1,keepdims=True);den=max(float(M.sum()),1.)
 loss=-(t*np.log(np.maximum(1e-300,A))).sum()/den
 e=(M*A-t)/den
 q=x@w['Q'];k=x@w['K']
 def pr(v):return (x.swapaxes(1,2)@v).sum(0)/np.sqrt(8)
 return loss,dict(Q=pr(e@k),K=pr(e.swapaxes(1,2)@q),geom=np.array([(e*g).sum()]))
def fit(x,g,t,val,seed,method):
 start=tstamp();rng=np.random.default_rng(seed)
 w=dict(Q=rng.normal(size=(10,8))*.32,K=rng.normal(size=(10,8))*.32,geom=np.zeros(1))
 m={k:np.zeros_like(v) for k,v in w.items()};b={k:v.copy() for k,v in m.items()};best=np.inf
 ind=np.flatnonzero(~val);logs=[];u=0
 for epoch in range(1,41):
    order=rng.permutation(ind)
    for j in range(0,len(order),64):
        ii=order[j:j+64];u+=1
        L,d=evaluate(w,x[ii],g[ii],t[ii])
        for k in w:
            m[k]=.9*m[k]+.1*d[k];b[k]=.999*b[k]+.001*d[k]**2
            w[k]-=.009*(m[k]/(1-.9**u))/(np.sqrt(b[k]/(1-.999**u))+1e-8)
    l=evaluate(w,x[val],g[val],t[val])[0];logs.append([method,seed,epoch,l])
    if l<best:best=l;ix=epoch;out={k:v.copy() for k,v in w.items()}
 elapsed=tstamp()-start
 np.savez(method+str(seed)+'.npz',**out)
 return logs,[method,seed,ix,best,elapsed]
def check(x,g,t):
 rng=np.random.default_rng(42);w=dict(Q=rng.normal(size=(10,8))*.25,K=rng.normal(size=(10,8))*.25,geom=np.array([.11]))
 for k in w:
    v=rng.normal(size=w[k].shape);z=w[k].copy();args=(x[:51],g[:51],t[:51])
    d=evaluate(w,*args)[1];w[k]=z+1e-5*v;hi=evaluate(w,*args)[0];w[k]=z-1e-5*v;lo=evaluate(w,*args)[0];w[k]=z
    assert abs((hi-lo)/2e-5-(v*d[k]).sum())<1.e-6
if __name__=='__main__':
 x,g,v,ts,cost=gen();log=[];sel=[]
 for y in ts.values():check(x,g,y)
 print('Gradient, split, trace identity checks passed',flush=True)
 for j,seed in enumerate(seeds):
    for k in range(3):
        m=list(ts)[(k+j)%3];ll,rr=fit(x,g,ts[m],v,seed,m);rr.append(rr[-1]+cost[m])
        print(rr,flush=True);sel.append(rr);log+=ll
 pd.DataFrame(log,columns='method fit epoch validation_CE'.split()).to_csv('epochs.csv',index=False)
 pd.DataFrame(sel,columns='method fit epoch validation_CE train_s all_s'.split()).to_csv('fits.csv',index=False)
