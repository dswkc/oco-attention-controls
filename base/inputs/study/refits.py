from experiment import *
from pathlib import Path
import inspect
import learn_move
import os
def refit(seed):
    wd=ROOT/f'fit{seed}';wd.mkdir(exist_ok=True)
    source=inspect.getsource(learn_move.main)
    assert source.count('np.random.default_rng(9217)')==1
    s=source.replace('np.random.default_rng(9217)',f'np.random.default_rng({seed})')
    ns={};exec(compile(s,'<refit>','exec'),dict(vars(learn_move)),ns)
    import shutil
    shutil.copyfile(ROOT/'states.npz',wd/'states.npz')
    os.chdir(wd);ns['main']()
    (wd/'states.npz').unlink();os.chdir(ROOT)
    return dict(np.load(wd/'direct.npz'))
def batch(job):
    fid,d,i,rep,key=job
    prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
    s=93100000+rep*1000000+fid*10000+d*100+i
    x=np.random.RandomState(s).rand(N,d)*10.-5.
    rows=[];curves=[]
    move.W=dict(np.load(f'fit{key}/direct.npz'))
    for m in ['Direct','Permuted','Shared']:
        prob.reset()
        rng=np.random.default_rng(s+49000000)
        def new(X,f,p,kind):
            if kind=='Permuted':return base(X,f,p,'Direct')[rng.permutation(len(X))]
            return base(X,f,p,kind)
        move.policy=new
        v,_,x0,_,_,_=move.one(m,lambda z:float(prob(np.clip(z,-5.,5.))),d,s,api.params,budget=300)
        assert np.array_equal(x,x0) and len(v)==prob.state.evaluations==300
        e=np.maximum(0.,np.minimum.accumulate(v)-prob.optimum.y)
        y=e/e[19]
        rows.append([fid,d,i,rep,s,key,m,e[19],y[-1],int(y[-1]<=.1)])
        curves.append(e)
    return rows,curves
if __name__=='__main__':
    a=refit(9217);print('maxdiff',max(np.max(abs(a[k]-move.W[k])) for k in a),flush=True)
    for k in a:np.testing.assert_allclose(a[k],move.W[k],rtol=1.e-10,atol=1.e-12)
    for k in [9218,9219]:refit(k)
    jobs=[(fid,d,i,r,k) for k in [9218,9219] for fid in range(1,25) for d in [5,10,20] for i in range(16,21) for r in range(3)]
    with Pool(6) as pool:a=pool.map(batch,jobs)
    z=pd.DataFrame([w for u,_ in a for w in u],columns='fid d instance rep seed fit method init_error residual success'.split())
    z.to_csv('refits.csv',index=False)
    np.savez_compressed('refits.npz',best_error=np.vstack([v for _,v in a]))
    print(z.groupby(['fit','method'])[['success','residual']].mean())
