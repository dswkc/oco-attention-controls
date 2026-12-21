from fixed import *
import platform,json
from importlib.metadata import version
times=pd.read_csv('fits.csv').query('fit==9217').set_index('method').all_s.to_dict()
names=['OCO','Rank','Direct','Interp','FullRank','Gain','GainPerm']
class Deadline(Exception):pass
def run_case(prob,m,s,d):
    prob.reset()
    ts=[];vals=[]
    def f(x):
        val=float(prob(np.clip(x,-5,5)))
        now=(tstamp()-start)*1000
        ts.append(now);vals.append(val)
        if now>25:raise Deadline
        return val
    start=tstamp()
    config(m,9217,s)
    try:move.one(m,f,d,s,(alpha,b,c),20,1200)
    except Deadline:pass
    total=1000*(tstamp()-start)
    assert len(ts)==prob.state.evaluations and len(ts)<=1200
    return np.array(ts),np.array(vals),total
def summarize(raw,tt,v):
    rows=[]
    for r in raw.itertuples():
        t=tt[r.Index,:r.n];x=v[r.Index,:r.n];assert (np.diff(t)>=0).all() and np.isfinite(x).all()
        relative=np.maximum(0,(np.minimum.accumulate(x)-r.fopt)/r.init_error)
        if len(x)>=20:assert np.isclose(relative[19],1)
        for limit in (10,25):
            for uses in (0,1000,10000):
                if uses and r.method=='Direct':continue
                tax=0 if uses==0 else 1000*times.get(head(r.method),0.)/uses
                n=np.searchsorted(t,limit-tax,side='right');valid=n>=20
                res=relative[n-1] if valid else np.nan
                rows.append([r.fid,r.d,r.instance,r.rep,r.seed,r.method,limit,uses,tax,n,int(valid),int(valid and res<=.1),res])
    t=pd.DataFrame(rows,columns='fid d instance rep seed method limit_ms uses offline_ms completed valid success residual'.split())
    t.to_csv('deadlines.csv',index=False)
    g=t.groupby(['limit_ms','uses','method']).agg(hits=('success','sum'),success=('success','mean'),runs=('success','size'),mean_completed=('completed','mean'),median_completed=('completed','median'),valid=('valid','sum'),tax=('offline_ms','mean'),mean_resid_valid=('residual','mean'))
    g.to_csv('clock_summary.csv');print(g.to_string())
if __name__=='__main__':
    initial_clock=tstamp()
    # Dedicated serial run, pre-load libraries/weights, one warm-up per method.
    warm=ioh.get_problem(1,instance=100,dimension=10,problem_class=ioh.ProblemClass.BBOB)
    for m in names:run_case(warm,m,1235567,10)
    rgen=np.random.default_rng(591357)
    jlist=list(product(range(1,25),[5,10,20],range(36,39)))
    tot=len(jlist)*2*len(names);T=np.full((tot,1200),np.nan);V=T.copy();raw=[]
    for rep in [0,1]:
        for ji in rgen.permutation(len(jlist)):
            fid,d,i=jlist[ji];s=211000000+fid*10000+d*100+i
            pr=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
            xx=np.random.RandomState(s).rand(20,d)*10.-5
            v0=np.asarray([pr(x) for x in xx]);err=v0.min()-pr.optimum.y
            assert err>0
            for seq,m in enumerate(rgen.permutation(names)):
                ts,z,total=run_case(pr,m,s,d);q=len(raw);n=len(ts)
                assert np.array_equal(z[:20],v0[:min(20,n)]) and (ts[-1]>25 or n==1200)
                V[q,:n]=z;T[q,:n]=ts
                raw.append([fid,d,i,rep,s,m,seq,pr.optimum.y,err,n,total])
            if len(raw)%252==0:print(len(raw),round(tstamp()-initial_clock,1),flush=True)
    t=pd.DataFrame(raw,columns='fid d instance rep seed method order fopt init_error n elapsed_ms'.split())
    t.to_csv('clock.csv',index=False)
    np.savez_compressed('clock.npz',completion_ms=T,objective=V)
    info={'platform':platform.platform(),'cpu':next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),'python':platform.python_version(),'libraries':{x:version(x) for x in ['numpy','scipy','ioh','pandas']}}
    Path('machine.json').write_text(json.dumps(info,indent=2))
    summarize(t,T,V)
