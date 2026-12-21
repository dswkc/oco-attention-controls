from retune import *
if __name__=='__main__':
 settings=dict(Direct=4,Shared=4,Permuted=4,Rank=10)
 with Pool(7) as pl:
    for b in [300,1200]:
        rows=[];paths=[]
        for a,p in pl.imap(test,product(range(1,25),[5,10,20],range(26,31),range(3),[b],[settings]),chunksize=2):
            rows+=a;paths+=p
        z=pd.DataFrame(rows,columns='fid d instance rep seed budget method idx init_error residual success calls'.split())
        print(b,z.groupby('method')[['success','residual','calls']].mean(),flush=True)
        z.to_csv(f'cross{b}.csv',index=False);np.savez_compressed(f'cross{b}.npz',best_error=np.array(paths))
