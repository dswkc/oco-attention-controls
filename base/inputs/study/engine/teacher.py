"""At a prescribed state replay a paired future with two feedback strengths.
The upstream optimizer and rng stream up to the branch are identical.
"""
from core import *
from multiprocessing import Pool
N=12
T=25
def gen(item):
    family,dim,rep=item
    k=TRAIN.index(family)*10000+dim*100+rep
    fun=problem(family,dim,100000+k)
    out=[]
    for step in (5,11,16,21):
        # Four-population horizon including restarts and any local calls.
        def rollout(g):
            state={};values={};trace=[]
            def oracle(x):
                if 'start' in state and len(trace)>=state['start']+4*N:raise Budget
                val=fun(x);trace.append(val);values[x.tobytes()]=val
                return val
            class Model(OCO):
                def _ocf(self,i,X):
                    if i<step:return super()._ocf(i,X)
                    if i==step:
                        f=np.array([values[x.tobytes()] for x in X])
                        state.update(start=len(trace),X=X.copy(),f=f,base=min(trace))
                    return feedback(self,i,g)
            try:Model(oracle,dim,(-5.,5.),pop_size=N,iters=T,seed=300000+k).optimize()
            except Budget:pass
            if 'start' not in state:return None
            assert len(trace)==state['start']+4*N
            state.update(end=min(trace),calls=len(trace))
            return state
        a=rollout(0.);b=rollout(1.)
        assert np.array_equal(a['X'],b['X']) and a['base']==b['base'] and np.array_equal(a['f'],b['f'])
        p=step/T
        out.append((encode(a['X'],a['f'],-5.,5.,p),d2mat(a['X'],-5.,5.),p,a['end'],b['end'],a['base'],rep>=36,k,a['calls']+b['calls']))
    return out
if __name__=='__main__':
    jobs=[(kind,d,r) for kind in TRAIN for d in (3,6,12,24) for r in range(45)]
    t=time.perf_counter()
    with Pool(int(os.environ.get('WORKERS','6'))) as pool:
        data=[v for part in pool.map(gen,jobs,chunksize=4) for v in part]
    records=dict(zip(['z','dist','p','end0','end1','start','validation','group','cost'],map(np.asarray,zip(*data))))
    np.savez_compressed('states.npz',**records)
    print('states, actual calls, seconds',len(data),records['cost'].sum(),time.perf_counter()-t)
    for valid in (False,True):
        v=records['validation']==valid
        a=records['end0'][v];b=records['end1'][v]
        print('valid',valid,'strong,ties,weak',sum(b<a),sum(b==a),sum(b>a))
