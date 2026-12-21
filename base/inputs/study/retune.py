from experiment import *
from itertools import product
grid=list(product([.35,.65,.95],[.20,.50],[.25,.55,.85]))
methods=['Direct','Rank','Shared','Permuted']
def solve(m,f,d,s,t,n,b):
 rng=np.random.default_rng(s+49000000)
 def new(X,f,p,kind):
    if kind=='Permuted':return base(X,f,p,'Direct')[rng.permutation(n)]
    return base(X,f,p,kind)
 move.policy=new
 v,_,x,_,_,_=move.one(m,f,d,s,t,n,b)
 assert np.array_equal(x,10*np.random.RandomState(s).rand(n,d)-5.)
 return v
def tune(job):
 m,j,k,d,r=job;code=TRAIN.index(k)*10000+100*d+r
 v=solve(m,move.bounded(k,d,5000000+code),d,6000000+code,grid[j],14,574)
 a=np.minimum.accumulate(v)[13:];return a/a[0]
def test(job):
 fid,d,i,r,b,settings=job
 prob=ioh.get_problem(fid,instance=i,dimension=d,problem_class=ioh.ProblemClass.BBOB)
 s=104100000+r*1000000+fid*10000+d*100+i
 def f(z):return float(prob(np.clip(z,-5.,5.)))
 q=[];ans=[]
 for m in methods:
    prob.reset()
    v=solve(m,f,d,s,grid[settings[m]],20,b)
    assert len(v)==prob.state.evaluations==b
    if q:assert np.array_equal(v[:20],initial)
    else:initial=v[:20].copy()
    a=np.maximum(0.,np.minimum.accumulate(v)-prob.optimum.y)
    y=a/a[19];hit=np.flatnonzero(y<=.1)
    q.append([fid,d,i,r,s,b,m,settings[m],a[19],y[-1],int(len(hit)>0),int(hit[0]+1) if len(hit) else b]);ans.append(a)
 return q,ans
if __name__=='__main__':
 with Pool(7) as pl:
    jobs=list(product(methods,range(18),TRAIN,[3,6,12,24],range(3)))
    v=np.array(pl.map(tune,jobs,chunksize=6))
    t=pd.DataFrame(jobs,columns='method idx task d rep'.split())
    t['final']=v[:,-1];t['integral']=v.mean(1);t['score']=(v[:,-1]+v.mean(1))/2
    t['rank']=t.groupby(['method','task','d','rep']).score.rank()
    t.to_csv('retune_validation.csv',index=False)
    np.savez_compressed('retune_validation.npz',residual=v)
    settings=t.groupby(['method','idx'])['rank'].mean().unstack().idxmin(axis=1).to_dict()
    print(settings,flush=True)
    assert settings['Direct']==10
    for b in [300,1200]:
        rows=[];paths=[]
        for a,p in pl.imap(test,product(range(1,25),[5,10,20],range(26,31),range(3),[b],[settings]),chunksize=2):
            rows+=a;paths+=p
        z=pd.DataFrame(rows,columns='fid d instance rep seed budget method idx init_error residual success calls'.split())
        print(b,z.groupby('method')[['success','residual','calls']].mean(),flush=True)
        z.to_csv(f'retune{b}.csv',index=False);np.savez_compressed(f'retune{b}.npz',best_error=np.array(paths))
