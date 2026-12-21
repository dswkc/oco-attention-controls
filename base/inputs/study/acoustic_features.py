"""Extract the study features from an independently obtained local WAV collection."""
import os
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import windows
from itertools import product
import csv, hashlib
os.chdir(Path(__file__).resolve().parent)
def save(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f, fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)
k=np.arange(1,13)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-14)
def extract(path,s):
    fs,x=read(path); assert fs==44100 and x.ndim==1
    x=x.astype(float);x-=x.mean()
    onset=np.argmax(np.abs(x)>.1*np.max(abs(x)))
    x=x[onset:onset+round(.18*fs)]
    assert len(x)==round(.18*fs)
    mag=abs(np.fft.rfft(x*windows.hann(len(x)),65536))
    hz=np.fft.rfftfreq(65536,1/fs)
    f0=[329.628,246.942,195.998,146.832,110.,82.407][s-1]
    sel=(hz>=.96*f0)&(hz<=1.04*f0)
    f=hz[sel][np.argmax(mag[sel])]
    amps=[]
    for h in k:
        band=min(.36*f,max(7.,.012*f*h))
        amps.append(mag[np.abs(hz-h*f)<=band].max())
    return unit(np.array(amps)),f,onset
def features():
    with open('audio_manifest.csv',encoding='utf-8-sig') as f: sums={r['path']:r['sha256'] for r in csv.DictReader(f)}
    assert len(sums)==144
    feats=[]
    for s,j,c in product(range(1,7),range(1,9),range(3)):
        name=f'string-{s}/{j}/{c+1:02}.wav';path=Path('audio')/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sums[name]
        vec,hz,idx=extract(path,s)
        feats.append(dict(string=s,mark=j,channel=c,fundamental_hz=hz,onset=idx,**{'h'+str(i+1):v for i,v in enumerate(vec)}))
    save('features.csv',feats)
if __name__ == '__main__':
    features()
