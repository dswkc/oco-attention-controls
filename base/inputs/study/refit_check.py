import os,hashlib
from pathlib import Path
import numpy as np,pandas as pd
os.chdir(Path(__file__).parent)
for l in open('refits.sha256'):
 h,p=l.split();assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
w=np.load('engine/direct.npz')
for k in w.files:np.testing.assert_allclose(w[k],np.load('fit9217/direct.npz')[k],rtol=1.e-10,atol=1.e-12)
a=pd.read_csv('refits.csv',float_precision='round_trip');b=np.load('refits.npz')['best_error']
assert b.shape==(6480,300) and not a.duplicated(['seed','method','fit']).any() and np.isfinite(b).all() and (np.diff(b,axis=1)<=0.).all()
orig=pd.read_csv('results300.csv',float_precision='round_trip')
orig=orig[orig.method.isin(a.method.unique())].copy();orig['fit']=9217
s=orig.drop_duplicates('seed').set_index('seed')
assert a.groupby('seed').size().eq(6).all() and np.array_equal(s.loc[a.seed].init_error,b[:,19])
assert np.array_equal(a.residual,b[:,-1]/b[:,19]) and np.array_equal(a.success,a.residual<=.1)
result=pd.concat([orig,a]).groupby(['fit','method']).agg(hits=('success','sum'),success=('success','mean'),residual=('residual','mean'))
print(result);result.to_csv('refit_summary.csv')
