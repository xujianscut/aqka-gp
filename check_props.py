"""Numerical check of the stability, alignment and adaptive-count propositions (dense problem, B=1e6 and 2e5)."""
import sys,json,numpy as np,multiprocessing as mp
from core import *
from data import get
from mech import stage1
s2=.09; n=200; m=n*(n+1)//2; iu=np.triu_indices(n,1)
def job(a):
    B,seed,rep=a; K,Ks,y,yt=get('dense',seed); rng=np.random.default_rng([rep,B,seed,5]); I=np.eye(n)
    if rep>=0: y=np.linalg.cholesky(K+s2*I)@np.random.default_rng([rep,11]).standard_normal(n)   # labels from the GP model
    e=stage1(K,B,rng); K1=e.Khat(); D=K1-K; w,V=np.linalg.eigh(K1); wp=np.clip(w,0,None); P=(V*(wp-w))@V.T; Kp=(V*wp)@V.T; Dp=Kp-K
    A=np.linalg.inv(K+s2*I); Ah=np.linalg.inv(Kp+s2*I); al=A@y; ah=Ah@y; f=lambda A_:.5*y@A_@y
    q=[ah@D@ah,ah@Dp@ah,2*(f(A)-f(Ah)),al@Dp@al,al@D@al]; assert q[0]<=q[1]+1e-9 and q[1]<=q[2]+1e-9 and q[2]<=q[3]+1e-9
    C=K+s2*I; rhs=-np.trace(P@(C/s2**2-A@C@A))
    op=np.linalg.norm(Dp,2); assert np.linalg.norm(ah-al)<=np.linalg.norm(Dp@al)/s2+1e-9<=np.linalg.norm(y)*op/s2**2+1e-9
    assert np.linalg.norm(ah-al+A@Dp@al)<=op**2*np.linalg.norm(al)/s2**2+1e-9 and op<=2*np.linalg.norm(D,2)+1e-9
    return q+[rhs]
def bias(a):
    B,rep=a; K,Ks,y,yt=get('dense',0); e=alloc(K,y,B,np.random.default_rng([rep,B,6]),sens_alpha,s2); E=(e.Khat()-K)[iu]; s=e.mat(e.t)[iu]; return E,E*s,s
if __name__=='__main__':
    with mp.get_context('spawn').Pool(8) as p:
        for B in (200000,1000000,20000000):
            q=np.array(p.map(job,[(B,0,r) for r in range(400)])); print(B,'GP labels: mean [ahDah, ahD+ah, 2df, aD+a, aDa, bound]',q.mean(0).round(2),'se',(q.std(0)/20).round(2))
        v=None; K=get('dense',0)[0]; v=(K*(1-K))[iu]
        for B in (200000,1000000):
            N=2000; S=[0,0,0,0,0]
            for E,ES,s in p.imap_unordered(bias,[(B,r) for r in range(N)],chunksize=20):
                for i,x in enumerate((E,E**2,ES,ES**2,s)): S[i]=S[i]+x/N
            b2=S[0]**2-(S[1]-S[0]**2)/N; sc2=S[2]**2-(S[3]-S[2]**2)/N
            print(B,'rms bias / rms error',np.sqrt(max(b2.mean(),0)/S[1].mean()),'rms score mean/ rms score',np.sqrt(max(sc2.mean(),0)/S[3].mean()),'E e^2/(v E s)',(S[3].sum()/(v*S[4]).sum()),'MSE/(v/s)',S[1].mean())
