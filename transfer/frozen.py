"""Exact feature and attention function bodies taken from the frozen project learn_move.py, excluding training and all external imports."""
import numpy as np
def features(x,f,p):
    # Scalar token features and a shared equivariant coordinate block.
    n,d=x.shape
    u=x-x.mean(0)
    r2=np.sum(u*u,1)
    g=u/np.sqrt(r2.mean()+1.e-25)
    _,inv,counts=np.unique(f,return_inverse=True,return_counts=True)
    rank=(counts.cumsum()-.5*(counts+1))[inv]/(n-1)
    y=(f-f.min())/max(1e-18,float(f.max()-f.min()))
    norm=np.sqrt(np.sum(g*g,1))
    v=np.empty((n,10))
    v[:,0]=1;v[:,1]=2*rank-1;v[:,2]=rank**2;v[:,3]=np.exp(-8*rank)
    v[:,4]=2*y-1;v[:,5]=np.sqrt(y)
    v[:,6]=np.tanh(norm-1);v[:,7]=np.tanh(norm**2-1)
    v[:,8]=p;v[:,9]=np.log(d)/np.log(30.)
    return v,np.clip(g@g.T,-20,20)
def attention(w,v,gram):
    q=v@w['Q'];k=v@w['K']
    logits=(q@k.swapaxes(-1,-2))/np.sqrt(8)+w['geom'][0]*gram
    a=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
