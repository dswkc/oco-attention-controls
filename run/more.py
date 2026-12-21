from fixed import *
from scipy.special import softmax
import hashlib
def diagnostic():
    ar=np.load('labels.npz')
    tr=pd.read_csv('teacher.csv')
    rows=[];inds=np.flatnonzero(ar['valid'])
    assert len(inds)==576
    X,C,raw,V,G,inc,F=[ar[k] for k in ['coords','centers','raw','V','G','best','F1']]
    for j in inds:
        u=tr.iloc[j//4];d=int(u['dim']);f=problem(u.family,d,int(u.seed));x=X[j,:,:d];h=raw[j,:,:d];z=C[j,:,:d]
        for (m,fit),p in W.items():
            A=lm.attention(p,V[j],G[j]);M=A@x
            y=np.clip(h+alpha*(M-z),-5,5)
            v=np.array([f(t) for t in y])
            oracle=np.maximum(0,(inc[j]-F[j])/inc[j])
            gain=np.maximum(0,(inc[j]-v)/inc[j])
            rows.append([j,int(u.seed),u.family,d,int(ar['sweep'][j]),m,fit,inc[j],min(v),float(gain.max()),int(min(v)<inc[j]),int((v<inc[j]).sum()),np.mean((A*oracle).sum(1)),np.mean(np.sum(A*A,axis=1)**-1)])
    t=pd.DataFrame(rows,columns='state teacher family d sweep method fit incumbent best_trial gain hit rows_better peer_gain eff_n'.split())
    assert len(t)==576*9
    t.to_csv('replay.csv',index=False)
    print(t.groupby('method')[['gain','hit','rows_better','peer_gain','eff_n']].mean())
def supplementary(job):
    fid,d,i,r=job;s=201000000+r*1000000+fid*10000+d*100+i
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    def f(x):return float(prob(np.clip(x,-5,5)))
    rows=[];curves=[]
    for m,seed in product(['Interp','FullRank'],seeds):
        prob.reset();gen=np.random.default_rng(s+49000000)
        def ctrl(X,f,p,kind):
            return lm.attention(W[(m,seed)],*lm.features(X,f,p))[gen.permutation(len(X))]
        move.policy=ctrl
        z,_,x,*_=move.one(m,f,d,s,(alpha,b,c),20,300)
        assert np.array_equal(x,10*np.random.RandomState(s).rand(20,d)-5)
        assert len(z)==prob.state.evaluations==300
        err=np.maximum(np.minimum.accumulate(z)-prob.optimum.y,0)
        ratio=err/err[19];hh=np.flatnonzero(ratio<=.1)
        rows.append((fid,d,i,r,s,m+'Perm',seed,prob.optimum.y,err[19],int(len(hh)>0),hh[0]+1 if len(hh) else 300,ratio[-1]))
        curves.append(z)
    return rows,curves
if __name__=='__main__':
    diagnostic()
    rows=[];curves=[]
    with Pool(5) as pool:
        for i,(r,y) in enumerate(pool.imap(supplementary,product(range(1,25),[5,10,20],range(31,36),range(3)))):
            rows.extend(r);curves.extend(y)
    t=pd.DataFrame(rows,columns='fid d instance rep seed method fit fopt init_error success calls residual'.split())
    assert len(t)==6480
    t.to_csv('additional.csv',index=False)
    np.savez_compressed('additional.npz',objective=np.array(curves))
    print(t.groupby(['method','fit'])[['success','calls','residual']].mean())
