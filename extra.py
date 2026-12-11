import os
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
import json,numpy as np
from multiprocessing import Pool
from core import *
def rm(e,Ks,y,yt,s2=.09):
    w,V=psd(e.Khat()); j=min(np.sqrt(e.n)*e.varbar(),.5); return float(np.sqrt(np.mean((yt-Ks@(V@((V.T@y)/(w+s2+j))))**2)))
def job(a):
    from data import get
    n,s,B=a; K,Ks,y,yt=get(n,s); o=dict(name=n,seed=s,B=B)
    f=lambda i:np.random.default_rng([s,B,i,77])
    o['uniform']=rm(uniform(K,y,B,f(0)),Ks,y,yt)
    for i,r in enumerate([0,.1,.2,.3,.5,.7]): o[f'rho{r}']=rm(alloc(K,y,B,f(1+i),sens_alpha,.09,rho=r) if r>0 else alloc0(K,y,B,f(1+i)),Ks,y,yt)
    for i,r in enumerate([0,.05,.2]): o[f'rw{r}']=rm(alloc(K,y,B,f(20+i),sens_alpha,.09,rw=r),Ks,y,yt)
    return o
def alloc0(K,y,B,rng):   # warm-up only, no uniform floor
    e=Est(K,rng); m=len(e.p); e.add(np.bincount(rng.integers(0,m,int(.1*B)),minlength=m)); R=B-e.used()
    Kh=e.Khat(); S=sens_alpha(Kh,y,.09); w=np.sqrt(S**2*np.clip(Kh*(1-Kh),1e-6,None)+1e-12)[e.iu]; t=R/w.sum()*w; d=np.floor(t).astype(int); d[np.argsort(-w)[:R-d.sum()]]+=1; e.add(d); return e
if __name__=='__main__':
    T=[(n,s,B) for n in ['dense','sparse','energy','concrete'] for s in range(40) for B in [200000,1000000,5000000,20000000]]
    with Pool(12) as p: R=p.map(job,T,chunksize=2)
    json.dump(R,open('floor.json','w'))
    for n in ['dense','sparse','energy','concrete']:
        for B in [200000,1000000,5000000,20000000]:
            v=[r for r in R if r['name']==n and r['B']==B]; u=np.mean([r['uniform'] for r in v])
            print(n,B,'%.3f'%u,{k:'%+.0f%%'%(100*(np.mean([r[k] for r in v])/u-1)) for k in v[0] if k[0]=='r'})
