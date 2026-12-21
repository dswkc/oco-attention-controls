from pathlib import Path
import os,sys,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parent
E=R.parent/'base'/'inputs'/'study'/'engine'
sys.path.insert(0,str(E))
import move, learn_move as lm
from core import OCO,TRAIN,problem,Budget
import numpy as np,pandas as pd,ioh
os.chdir(R)
base_policy=move.policy
alpha,b,c=.65,.5,.55
seeds=[9217,9218,9219]
modes=['Interp','FullRank','Gain','GainPerm','GainShared']
def tstamp():return time.perf_counter()
