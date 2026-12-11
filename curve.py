import os
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
import json,numpy as np
from multiprocessing import Pool
from core import *
JG=np.logspace(-3,1.3,30)
def job(a):
    from data import get
    n,s=a; K,Ks,y,yt=get(n,s); w,V=psd(K); al=V@((V.T@y)/(w+.09)); S=np.outer(abs(al),abs(al))[np.triu_indices(len(y))]
    S=np.sort(S)[::-1]; N=len(S); c=np.cumsum(S)/S.sum(); g=1-2*np.mean(np.cumsum(S[::-1])/S.sum())+1/N
    o=dict(name=n,seed=s,gini=float(g),top20=float(c[int(.2*N)-1]),lor=np.interp(np.linspace(0,1,101),np.arange(N+1)/N,np.r_[0,c]).tolist())
    for i,(a,f) in enumerate([('uniform',lambda r:uniform(K,y,10**6,r)),('alpha',lambda r:alloc(K,y,10**6,r,sens_alpha,.09))]):
        e=f(np.random.default_rng([s,5,i])); w,V=psd(e.Khat())
        o[a]=[float(np.sqrt(np.mean((yt-Ks@(V@((V.T@y)/(w+.09+j))))**2))) for j in JG]; o[a+'_jc']=float(min(np.sqrt(e.n)*e.varbar(),.5)); o[a+'_jt']=float(np.sqrt(e.n*e.varbar()))
    return o
if __name__=='__main__':
    with Pool(12) as p: R=p.map(job,[(n,s) for n in ['dense','sparse','energy','concrete','kin8nm','california'] for s in range(40)])
    json.dump(dict(JG=JG.tolist(),R=R),open('curve.json','w'))
    for n in ['dense','sparse','energy','concrete','kin8nm','california']:
        v=[r for r in R if r['name']==n]; u=np.mean([r['uniform'] for r in v],0); a=np.mean([r['alpha'] for r in v],0)
        print(n,'gini %.2f top20 %.2f'%(np.mean([r['gini'] for r in v]),np.mean([r['top20'] for r in v])),'best fixed j: unif %.3f at %.2f; aqka %.3f at %.2f'%(u.min(),JG[u.argmin()],a.min(),JG[a.argmin()]))
