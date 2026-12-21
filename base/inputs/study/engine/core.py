"""Fixed upstream OCO, state encoding and prescribed experimental tasks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from pathlib import Path
import math, time, urllib.request, hashlib, csv
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
REV='f8fd82b776a447e0eab337e8502386fff3b1b58e'
def fetch():
    Path('oco').mkdir(exist_ok=True)
    for name,check in [('algorithm','e975534152a2a8d0b484b07565c5b972317ff2c98b92c03a4fd65aef4167b185'),
                       ('utils','0670021085be4f12572b5b5f54c4950b4a7a3e592030b29a6a64eab3cf097709')]:
        p=Path('oco')/(name+'.py')
        if not p.exists():
            data=urllib.request.urlopen('https://raw.githubusercontent.com/Farek-Lazhar/OCO/'+REV+'/'+p.as_posix(),timeout=60).read()
            if hashlib.sha256(data).hexdigest()!=check: raise ValueError(name)
            p.write_bytes(data)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==check
    Path('oco/__init__.py').touch(exist_ok=True)
fetch()
from oco.algorithm import OCO
class Budget(Exception): pass
# Separate training/validation and evaluation functions.
TRAIN=['L1','L4','Cigar','CosMix','Prefix','Alpine']
TEST=['Sphere','Ellipsoid','Rosenbrock','Rastrigin','Ackley','Griewank','Zakharov','Levy','RotEllipsoid','RotRastrigin']
METHODS=['OCO','Self','Hybrid']
DIMS=[5,10,30]
NREP=30
POP=20
BUDGET=1620
def problem(kind,d,seed):
    rng=np.random.default_rng(seed)
    center=rng.uniform(-2.5,2.5,size=d)
    w=np.geomspace(1,1e4,d)
    j=np.arange(1,d+1)
    inv=1/np.sqrt(j)
    rot=np.linalg.qr(rng.standard_normal((d,d)))[0] if kind.startswith('Rot') else None
    def fun(x):
        z=x-center
        if rot is not None:z=rot@z
        if kind=='L1':return np.abs(z).sum()
        if kind=='L4':return (j@(z**4))
        if kind=='Cigar':return z[0]**2+1e4*(z[1:]@z[1:])
        if kind=='CosMix':return z@z+3*(1-np.cos(3*z)).sum()
        if kind=='Prefix':
            s=z.cumsum();return s@s
        if kind=='Alpine':return np.abs(z*np.sin(z)+0.1*z).sum()
        if kind=='Sphere':return z@z
        if kind.endswith('Ellipsoid'):return w@(z*z)
        if kind=='Rosenbrock':
            a=z+1; v=a[1:]-a[:-1]**2;return 100*(v@v)+z[:-1]@z[:-1]
        if kind.endswith('Rastrigin'):return z@z+10*(1-np.cos(2*np.pi*z)).sum()
        if kind=='Ackley':return 20*(1-math.exp(-.2*math.sqrt((z@z)/d)))+math.e-math.exp(np.cos(2*np.pi*z).mean())
        if kind=='Griewank':
            q=100*z;return (q@q)/4000+1-np.cos(q*inv).prod()
        if kind=='Zakharov':
            a=(.5*j)@z;return z@z+a*a+a**4
        if kind=='Levy':
            a=1+z/4
            return math.sin(np.pi*a[0])**2+((a[:-1]-1)**2*(1+10*np.sin(np.pi*a[:-1]+1)**2)).sum()+(a[-1]-1)**2*(1+math.sin(2*np.pi*a[-1])**2)
        raise ValueError(kind)
    assert abs(fun(center))<1e-10
    return fun
def encode(X,f,lo,hi,p):
    # No pairwise distances here. Scalar features use current evaluations, not historical best fx.
    n,d=X.shape
    z=np.zeros((n,36),float)
    z[:,:d]=((X-lo)/(hi-lo)-.5)*np.sqrt(30/d)
    # Stable ties. Fitness ranks and scale-free regret.
    _,idx,cnt=np.unique(f,return_inverse=True,return_counts=True)
    z[:,30]=2*((cnt.cumsum()-.5*(cnt+1))[idx])/(n-1)-1
    z[:,31]=2*(f-f.min())/max(np.ptp(f),1.e-14)-1
    z[:,32]=2*p-1
    z[:,33]=float(d>8)
    z[:,34]=d/30
    z[:,35]=1.
    return z
def d2mat(X,lo,hi):
    x=(X-lo)/(hi-lo)
    x2=(x*x).sum(-1)
    return np.maximum(0,(x2[:,None]+x2[None,:]-2*(x@x.T))/X.shape[1])
def feedback(self,i,g):
    p=i/self.n
    a=float(g)*p**2
    base=2*(1.-p) if self.dim<=self.d0 else .5
    return base*(1+self.gamma_ocf*a),a
def write_csv(name,rows):
    with open(name,'w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
