"""Mechanism controls for the second stage (QST revision).
Arms differ only in the source of the sensitivity or in which samples enter the estimate:
 own      standard allocator (sensitivity from the same first-stage data that are pooled)
 indep    sensitivity from an independent first-stage estimate with identical noise level
 exact    sensitivity from the exact kernel
 smooth   rms of the sensitivity over 20 independent first-stage estimates
 redraw   counts s_ij of 'own', but all outcomes drawn afresh (non-adaptive estimate with the same design)
 exredraw same for 'exact'
"""
import json,sys,numpy as np,multiprocessing as mp
from scipy import stats
from core import *
from data import get
def stage1(K,B,rng,rho=.5,rw=.1):
    e=Est(K,rng); m=len(e.p); e.add(np.bincount(rng.integers(0,m,int(rw*B)),minlength=m)); e.add(np.full(m,max(1,int(rho*B)//m))); return e
def top(e,S,Kv,B):
    R=B-e.used(); w=np.sqrt(S**2*np.clip(Kv*(1-Kv),1e-6,None)+1e-12)[e.iu]; t=R/w.sum()*w; d=np.floor(t).astype(int); l=R-d.sum()
    if l>0: d[np.argsort(-w)[:l]]+=1
    e.add(d); return e
def lin(Kh,Kt,Ks,y,tau):
    """relative error of the first-order prediction of the change in the test means, after projection"""
    n=len(y); w,V=psd(Kh); Kp=(V*w)@V.T; D=Kp-Kt; A0=np.linalg.inv(Kt+tau*np.eye(n)); a=A0@y
    act=Ks@((V@((V.T@y)/(w+tau)))-a); fo=-Ks@(A0@(D@a))
    return np.linalg.norm(fo-act)/np.linalg.norm(act), np.corrcoef(fo,act)[0,1], np.linalg.norm(D,2)
def influence(Kh,Ks,y,tau,s):
    """exact mean squared change of the test means when one pair moves by one standard error of its estimate, at Kh"""
    n=len(y); w,V=psd(Kh); P=(V/(w+tau))@V.T; a=P@y; G=P@(Ks.T@Ks/len(Ks))@P; d=np.sqrt(np.clip(Kh*(1-Kh),1e-6,None)/s); q=P+1/d
    pi=np.diag(P)[:,None]*np.ones((1,n)); pj=pi.T; det=pi*pj-q**2; ai=a[:,None]; aj=a[None]
    z1=(pj*ai-q*aj)/det; z2=(pi*aj-q*ai)/det; g=np.diag(G); return z1**2*g[:,None]+z2**2*g[None]+2*z1*z2*G
def run(a):
    name,seed,B=a; K,Ks,y,yt=get(name,seed); s2=.09; n=len(y); m=n*(n+1)//2; o=dict(name=name,seed=seed,B=B)
    R=lambda k:np.random.default_rng([seed,B,77,k])
    def ev(e,k): r=evaluate(e,Ks,y,yt,s2,K,max(1,B//m),R(90+k)); o[k_names[k]]={q:float(r[q]) for q in ['rmse_code','rmse_loo','rmse_thy','mlerr_none']}
    k_names=['uniform','own','indep','exact','smooth','redraw','exredraw']
    ev(uniform(K,y,B,R(0)),0)
    e=stage1(K,B,R(1)); K1=e.Khat(); S=sens_alpha(K1,y,s2); top(e,S,K1,B); ev(e,1); cnt=e.t.copy()
    f=stage1(K,B,R(2)); K2=f.Khat(); e=stage1(K,B,R(1)); top(e,sens_alpha(K2,y,s2),K2,B); ev(e,2)
    Sx=np.abs(np.outer(*[np.linalg.solve(K+s2*np.eye(n),y)]*2)); e=stage1(K,B,R(1)); top(e,Sx,K1,B); ev(e,3); cx=e.t.copy()
    KS=[stage1(K,B,R(10+i)).Khat() for i in range(20)]; Sm=np.sqrt(np.mean([sens_alpha(k,y,s2)**2 for k in KS],0)); e=stage1(K,B,R(1)); top(e,Sm,K1,B); ev(e,4)
    e=Est(K,R(3)); e.add(cnt); ev(e,5); e=Est(K,R(4)); e.add(cx); ev(e,6)
    iu=np.triu_indices(n,1); u=uniform(K,y,B,R(5)); vb=u.varbar(); s=B/m
    for k,j in dict(none=0.,lin=min(np.sqrt(n)*vb,.5),sqrt=np.sqrt(n*vb)).items(): o['lin_'+k]=[float(x) for x in lin(u.Khat(),K,Ks,y,s2+j)]+[s2+j]
    T=np.mean([influence(k,Ks,y,s2,.6*s) for k in KS],0)[iu]; w=lambda S,Kv:(S*np.sqrt(np.clip(Kv*(1-Kv),1e-6,None)))[iu]
    sp=lambda x:float(stats.spearmanr(x,T)[0]); top20=np.argsort(-T)[:len(T)//5]; sh=lambda x:float(len(np.intersect1d(np.argsort(-x)[:len(T)//5],top20))/len(top20))
    W=dict(own=w(S,K1),exact=w(Sx,K),smooth=w(Sm,K1)); o['rank']={k:[sp(x),sh(x)] for k,x in W.items()}
    return o
if __name__=='__main__':
    J=[(s,k,B) for s in ['dense','sparse','energy','concrete','kin8nm','california'] for k in range(int(sys.argv[1])) for B in [200000,1000000,5000000,20000000]]
    with mp.get_context('spawn').Pool(8) as p: r=p.map(run,J,chunksize=2)
    json.dump(r,open(sys.argv[2],'w'))
