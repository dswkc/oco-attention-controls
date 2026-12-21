from fixed import *
from scipy.optimize import brentq
from scipy.special import softmax
def effective(A):return np.mean(1./np.sum(A*A,axis=-1))
def calibrate():
    z=np.load('labels.npz');x=z['V'][~z['valid']];g=z['G'][~z['valid']]
    rows=[]
    for seed in seeds:
        targets={m:effective(lm.attention(W[(m,seed)],x,g)) for m in ['Interp','Gain']}
        for m,ref in [('Gain','Interp'),('Interp','Gain')]:
            w=W[(m,seed)]
            scores=((x@w['Q'])@(x@w['K']).swapaxes(-1,-2))/np.sqrt(8)+w['geom'][0]*g
            def kappa(s):return effective(softmax(scores*s,axis=2))
            a=brentq(lambda s:kappa(s)-targets[ref],.01,100)
            assert abs(kappa(a)-targets[ref])<1e-8
            rows.append([seed,m,a,targets[m],kappa(a)])
    t=pd.DataFrame(rows,columns='fit head multiplier before after'.split());t.to_csv('calibration.csv',index=False);print(t,flush=True)
def experiment(job):
    fid,d,i,r=job;s=221000000+r*1000000+fid*10000+d*100+i
    S=pd.read_csv('calibration.csv').set_index(['head','fit']).multiplier.to_dict()
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    def f(x):return float(prob(np.clip(x,-5,5)))
    rows=[];curves=[]
    for m,seed in list(product(['Interp','Gain','InterpFlat','GainSharp','SharpPerm'],seeds))+[('Rank',0)]:
        prob.reset();gen=np.random.default_rng(s+49000000)
        def ctrl(X,f,p,kind):
            if m=='Rank':return base_policy(X,f,p,'Rank')
            h='Interp' if m.startswith('Interp') else 'Gain'
            w=W[(h,seed)]
            if h!=m:
                scale=S[h,seed];w=dict(Q=w['Q']*scale,K=w['K'],geom=w['geom']*scale)
            A=lm.attention(w,*lm.features(X,f,p))
            return A[gen.permutation(len(X))] if m=='SharpPerm' else A
        move.policy=ctrl
        z,_,x,*_=move.one(m,f,d,s,(alpha,b,c),20,300)
        assert np.array_equal(x,10*np.random.RandomState(s).rand(20,d)-5)
        assert len(z)==prob.state.evaluations==300
        err=np.maximum(np.minimum.accumulate(z)-prob.optimum.y,0)
        ratio=err/err[19];hh=np.flatnonzero(ratio<=.1)
        rows.append((fid,d,i,r,s,m,seed,prob.optimum.y,err[19],int(len(hh)>0),hh[0]+1 if len(hh) else 300,ratio[-1]))
        curves.append(z)
    return rows,curves
if __name__=='__main__':
    calibrate()
    rows=[];curves=[]
    with Pool(6) as pool:
        for i,(r,y) in enumerate(pool.imap(experiment,product(range(1,25),[5,10,20],range(39,44),range(3)))):
            rows.extend(r);curves.extend(y)
    t=pd.DataFrame(rows,columns='fid d instance rep seed method fit fopt init_error success calls residual'.split())
    assert len(t)==17280
    t.to_csv('scaled.csv',index=False)
    np.savez_compressed('scaled.npz',objective=np.array(curves))
    print(t.groupby(['method','fit'])[['success','calls','residual']].mean())
