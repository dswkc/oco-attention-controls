from pathlib import Path
import numpy as np,pandas as pd,os,hashlib
from scipy.stats import rankdata
os.chdir(Path(__file__).parent)
dt=pd.read_csv('transfer.csv',float_precision='round_trip');assert len(dt)==1680 and dt.groupby(['string','rep','budget']).size().eq(7).all()
X=pd.read_csv('features.csv').sort_values(['string','mark','channel']).to_numpy()[:,5:].reshape(6,8,3,12)
G=pd.read_csv('grid.csv');assert len(G)==48
def check(t,y):
    K=np.arange(1.,13.);S=np.abs(np.sin(y[...,None,None]*np.pi/652*K)*np.sin(np.array([160.,102.,43.25])[:,None]*np.pi/652*K)/K)
    S=S/np.linalg.norm(S,axis=-1,keepdims=True)
    return ((S-X[t])**2).sum(-1).mean((1,2))
Y=dt.to_numpy()[:,8:].astype(float)
np.testing.assert_allclose(check(dt.string.to_numpy()-1,Y),dt.loss,atol=1.e-13)
np.testing.assert_allclose(np.abs(Y-np.arange(30,171,20)).mean(1),dt.mae)
np.testing.assert_allclose(check(np.arange(6),G.grid_mm.to_numpy().reshape(6,8)),G.groupby('string').loss.mean())
for budget,g in dt.groupby('budget'):
    V=np.load('transfer.npz')['calls'+str(budget)]
    assert np.isfinite(V).all() and V.shape==(840,budget) and np.array_equal(V.min(1),g.loss)
    assert np.array_equal(V[:,:20].reshape(120,7,20),np.repeat(V[::7,None,:20],7,axis=1)) and (g.neval<=budget).all()
    z=g.groupby(['string','method']).mae.mean().unstack()
    print(budget,'strings lower MAE than OCO, Rank, Permuted',sum(z.Direct<z.OCO),sum(z.Direct<z.Rank),sum(z.Direct<z.Permuted))
dt.groupby(['budget','method'])[['neval','loss','mae']].mean().to_csv('application.csv')
dt.groupby(['budget','method','string'])[['neval','loss','mae']].mean().to_csv('perstring.csv')
print('OK')
