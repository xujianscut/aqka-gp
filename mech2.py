"""Second set of controls: alignment of first-stage errors with the sensitivity, estimated-kernel versions of the
variance / leverage rules, mixtures, and signed decomposition of the likelihood error."""
import json,sys,numpy as np,multiprocessing as mp
from core import *
from data import get
from mech import stage1,top
def dec(e,y,K,s2):
    w,V=psd(e.Khat()); wt,Vt=np.linalg.eigh(K); wt=np.clip(wt,0,None)
    return float(.5*((V.T@y)**2/(w+s2)).sum()-.5*((Vt.T@y)**2/(wt+s2)).sum()),float(.5*np.log(w+s2).sum()-.5*np.log(wt+s2).sum())
def run(a):
    name,seed,B=a; K,Ks,y,yt=get(name,seed); s2=.09; n=len(y); m=n*(n+1)//2; o=dict(name=name,seed=seed,B=B); R=lambda k:np.random.default_rng([seed,B,77,k])
    I=np.eye(n); ax=np.linalg.solve(K+s2*I,y); iu=np.triu_indices(n,1)
    def ev(nm,e):
        r=evaluate(e,Ks,y,yt,s2,K,max(1,B//m),R(90)); f,l=dec(e,y,K,s2); o[nm]=dict(rmse_code=float(r['rmse_code']),rmse_loo=float(r['rmse_loo']),fit=f,logdet=l)
    ev('uniform',uniform(K,y,B,R(0)))
    e=stage1(K,B,R(1)); K1=e.Khat(); s1=e.mat(e.t); D=K1-K; np.fill_diagonal(D,0)
    w,V=psd(K1); Ai=(V/(w+s2))@V.T; ah=Ai@y; K2=stage1(K,B,R(2)).Khat(); w2,V2=psd(K2); a2=V2@((V2.T@y)/(w2+s2))
    z=lambda a:float((np.outer(a,a)*D)[iu].sum()/np.sqrt(((np.outer(a,a)**2)*K*(1-K)/s1)[iu].sum())); o['align']=dict(own=z(ah),indep=z(a2),exact=z(ax))
    c1=e.c.copy(); t1=e.t.copy(); p1=e.p.copy()
    S=np.abs(np.outer(ah,ah)); Sx=np.abs(np.outer(ax,ax)); top(e,S,K1,B); ev('own',e)
    Df=e.Khat()-K; np.fill_diagonal(Df,0); sf=e.mat(e.t); o['align']['after']=float((np.outer(ah,ah)*Df)[iu].sum()/np.sqrt(((np.outer(ah,ah)**2)*K*(1-K)/sf)[iu].sum()))
    one=np.ones((n,n)); H=lambda Kx:np.diag(Kx@np.linalg.inv(Kx+s2*I)); lv=lambda h:(h[:,None]+h[None])/np.sqrt(np.clip(K1*(1-K1),1e-6,None))
    Kp=(V*w)@V.T
    for nm,SS,Kv in [('var_est',one,K1),('var_exact',one,K),('lev_est',lv(np.clip(H(Kp),1e-6,1)),K1),('lev_exact',lv(np.clip(H(K),1e-6,1)),K1)]:
        e=stage1(K,B,R(1)); top(e,SS,Kv,B); ev(nm,e)
    for nm,SS in [('own',S),('exact',Sx)]:
        W=(SS*np.sqrt(np.clip(K1*(1-K1),1e-6,None)))
        for lam in (.7,.3):
            q=lam*W/W[np.triu_indices(n)].sum()+(1-lam)/m; e=stage1(K,B,R(1)); top(e,q/np.sqrt(np.clip(K1*(1-K1),1e-6,None)),K1,B); ev(f'mix_{nm}_{lam}',e)
    return o
if __name__=='__main__':
    J=[(s,k,B) for s in ['dense','sparse','energy','concrete','kin8nm','california'] for k in range(int(sys.argv[1])) for B in [200000,1000000,5000000,20000000]]
    with mp.get_context('spawn').Pool(8) as p: r=p.map(run,J,chunksize=2)
    json.dump(r,open(sys.argv[2],'w'))
