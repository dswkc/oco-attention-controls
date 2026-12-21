"""One hook on the fixed OCO optimizer, after its stochastic proposal and before its boundary projection."""
from learn_move import *
from benchmark import run_once
import inspect,textwrap
import oco.algorithm as mod
W=dict(np.load('direct.npz'))
def policy(X,f,p,kind):
    if kind=='Direct' or kind=='Shared':
        a=attention(W,*features(X,f,p))
        return a if kind=='Direct' else np.broadcast_to(a.mean(0),a.shape)
    if kind=='Rank':
        _,inv,counts=np.unique(f,return_inverse=True,return_counts=True)
        rank=(counts.cumsum()-.5*(counts+1))[inv]/(len(X)-1)
        w=np.exp(-8*rank);return np.broadcast_to(w/w.sum(),(len(X),len(X)))
    if kind=='Uniform':return np.full((len(X),len(X)),1/len(X))
    raise ValueError(kind)
class Move(OCO):
    def _ocf(self,i,X):
        p=i/self.n
        a,b,c=self.tune
        f=np.asarray([self.seen[v.tobytes()] for v in X])
        att=policy(X,f,p,self.kind)
        # Freeze the population and all attention vectors before updating any candidate.
        self.before=X.copy()
        sigma=np.maximum(X.std(0),1e-10*(self.ub-self.lb))
        self.radius=2.5*sigma
        self.step=X+a*(att@X-X)+c*(1.-.8*p**2)*sigma*self.rng.standard_normal(X.shape)
        self.b=b
        return super()._ocf(i,X)
    def mix(self,j,proposal):
        delta=proposal-self.before[j]
        return self.step[j]+self.b*np.minimum(self.radius,np.maximum(-self.radius,delta))
# Avoid vendoring third-party source. Transform the verified upstream function locally.
src=textwrap.dedent(inspect.getsource(OCO.optimize))
entry='            # Boundary enforcement and evaluation'
assert src.count(entry)==1
src=src.replace(entry,'            X[j] = self.mix(j, X[j])\n'+entry)
ns={}
exec(compile(src,'<oco-move>','exec'),dict(vars(mod)),ns)
Move.optimize=ns['optimize']
def one(kind,fun,d,seed,tune,n=POP,budget=BUDGET,bounds=(-5.,5.),logpoints=False):
    if kind in METHODS:return run_once(kind,fun,d,seed,n,budget,bounds,logpoints)
    assert budget%n==0
    seconds=time.perf_counter;seen={};values=[];points=[];cost=[]
    def objective(x):
        if len(values)>=budget:raise Budget
        val=float(fun(x));seen[x.tobytes()]=val
        if logpoints or len(values)<n:points.append(x.copy())
        values.append(val);cost.append(seconds()-start)
        return val
    t0=time.process_time();start=seconds()
    opt=Move(objective,d,bounds,pop_size=n,iters=budget//n-1,seed=seed)
    opt.seen=seen;opt.kind=kind;opt.tune=tune;opt.rng=np.random.default_rng(seed+80000000)
    try:opt.optimize()
    except Budget:pass
    total=seconds()-start;cpu=time.process_time()-t0
    assert len(values)==budget and np.isfinite(values).all()
    return np.asarray(values),np.asarray(cost),np.array(points),total,cpu,None
def bounded(kind,d,seed):
    orig=problem(kind,d,seed)
    if d>=10:return orig
    def fun(x):
        if min(x)<-5. or max(x)>5.:return orig(np.clip(x,-5.,5.))
        return orig(x)
    return fun
