from common import *
from multiprocessing import Pool
from itertools import product
W={(m,seed):dict(np.load(m+str(seed)+'.npz')) for m in ['Interp','FullRank','Gain'] for seed in seeds}
def config(m,fit,s):
    stream=np.random.default_rng(s+49000000)
    def lookup(X,f,p,kind):
        if m=='Rank':return base_policy(X,f,p,'Rank')
        if m in ['Direct','Permuted']:A=base_policy(X,f,p,'Direct')
        else:A=lm.attention(W[(head(m),fit)],*lm.features(X,f,p))
        if m in ['GainPerm','Permuted']:return A[stream.permutation(len(X))]
        if m=='GainShared':return np.broadcast_to(A.mean(0),A.shape)
        return A
    move.policy=lookup
def head(m):return 'Gain' if m.startswith('Gain') else m
def runner(z):
    fid,d,i,r=z;s=201000000+r*1000000+fid*10000+d*100+i
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    def f(x):return float(prob(np.clip(x,-5,5)))
    methods=[(m,0) for m in ['OCO','Rank','Direct','Permuted']]+list(product(modes,seeds))
    initial=None;outputs=[];curves=[]
    for ix in np.random.default_rng(s+71).permutation(len(methods)):
        m,fit=methods[ix];prob.reset();config(m,fit,s)
        z,_,x,*_=move.one(m,f,d,s,(alpha,b,c),20,300)
        assert len(z)==prob.state.evaluations==300 and np.isfinite(z).all()
        if initial is None:initial=z[:20]
        assert np.array_equal(x,10*np.random.RandomState(s).rand(20,d)-5) and np.array_equal(initial,z[:20])
        err=np.maximum(np.minimum.accumulate(z)-prob.optimum.y,0)
        assert err[19]>0
        ratio=err/err[19];h=np.flatnonzero(ratio<=.1)
        outputs.append((fid,d,i,r,s,m,fit,prob.optimum.y,err[19],int(len(h)>0),h[0]+1 if len(h) else 300,ratio[-1]))
        curves.append(z)
    return outputs,curves
if __name__=='__main__':
    rows=[];curves=[];start=tstamp()
    with Pool(6) as pool:
        for i,(r,y) in enumerate(pool.imap(runner,product(range(1,25),[5,10,20],range(31,36),range(3)))):
            rows.extend(r);curves.extend(y)
            if (i+1)%45==0:print('pairs',i+1,'runs',len(rows),'seconds',round(tstamp()-start,1),flush=True)
    t=pd.DataFrame(rows,columns='fid d instance rep seed method fit fopt init_error success calls residual'.split())
    assert len(t)==20520
    t.to_csv('fixed.csv',index=False)
    np.savez_compressed('fixed.npz',objective=np.array(curves))
    print(t.groupby(['method','fit'])[['success','calls','residual']].mean())
