"""Exploratory center geometry on fixed teacher states. No objective calls."""
from pathlib import Path
import numpy as np,pandas as pd,os
from scipy.special import softmax
os.chdir(Path(__file__).resolve().parent)
dt=np.load('labels.npz')
cal=pd.read_csv('calibration.csv')
out=[]
for split,mask in [('train',~dt['valid']),('validation',dt['valid'])]:
 V,G,X=[dt[n][mask] for n in ('V','G','coords')]
 X=X-X.mean(axis=1,keepdims=True)
 R2=(X**2).sum(axis=-1).mean(axis=-1);assert (R2>0).all()
 for row in cal.itertuples():
    w=np.load(row.head+str(row.fit)+'.npz')
    logits=(V@w['Q'])@(V@w['K']).swapaxes(-1,-2)/np.sqrt(8)+w['geom']*G
    for scaled,temp,ref in [(0,1,row.before),(1,row.multiplier,row.after)]:
        A=softmax(temp*logits,axis=-1);Z=A@X;M=Z.mean(axis=1,keepdims=True)
        k=1/(A**2).sum(axis=-1)
        if split=='train':np.testing.assert_allclose(k.mean(),ref,rtol=1.e-10)
        D=(Z**2).sum(axis=-1).mean(axis=-1)/R2
        B=(M[:,0,:]**2).sum(axis=-1)/R2
        L=((Z-M)**2).sum(axis=-1).mean(axis=-1)/R2
        np.testing.assert_allclose(D,B+L,atol=1.e-12)
        out.append([split,len(V),row.head,row.fit,scaled,temp,k.mean(),D.mean(),B.mean(),L.mean()])
t=pd.DataFrame(out,columns='split n method fit rescaled multiplier eff_n total centroid spread'.split())
t.to_csv('geometry.csv',index=False)
print(t.groupby(['split','method','rescaled'])[['eff_n','total','centroid','spread']].mean())
