"""Bandwidth learning, protocol of phase0_gp_hyperlearn.py (n=120, d=4, 20 steps) with more seeds, an exact-kernel reference,
a regularised likelihood and a non-adaptive redraw control."""
import json,sys,numpy as np,multiprocessing as mp
from core import *
from mech import stage1,top
def data(seed,gt):
    r=np.random.default_rng(seed); X=r.standard_normal((180,4)); L=np.linalg.cholesky(rbf(X,X,gt)+1e-6*np.eye(180)); y=L@r.standard_normal(180)+.3*r.standard_normal(180); return X[:120],X[120:],y[:120],y[120:]
def run(a):
    seed,B,gt,g0,arm,rule=a; X,Xt,y,yt=data(seed,gt); s2=.09; n=120; rng=np.random.default_rng([seed,B,int(gt*1000),int(g0*1000),['exact','uniform','alpha','marg','redraw'].index(arm),int(round(float(rule)*1000))]); D2=((X[:,None]-X[None])**2).sum(-1); lg=np.log(g0); tr=[g0]
    for t in range(20):
        g=np.exp(lg); K=rbf(X,X,g); dK=-g*D2*K; j=0.
        if arm=='exact': Kh=K
        else:
            if arm=='uniform': e=uniform(K,y,B,rng)
            else:
                e=stage1(K,B,rng); K1=e.Khat(); top(e,(sens_marg if arm=='marg' else sens_alpha)(K1,y,s2),K1,B)
                if arm=='redraw': c=e.t.copy(); e=Est(K,rng); e.add(c)
            Kh=e.Khat(); j=float(rule)*np.sqrt(n*e.varbar())
        w,V=psd(Kh,1e-6); Ai=(V/(w+s2+j))@V.T; al=Ai@y; gr=float(np.clip((.5*(Ai-np.outer(al,al))*dK).sum(),-5,5)); lg=float(np.clip(lg-.05*gr,np.log(1e-3),np.log(10))); tr.append(float(np.exp(lg)))
    g=tr[-1]; a=np.linalg.solve(rbf(X,X,g)+s2*np.eye(n),y); return dict(seed=seed,B=B,gt=gt,g0=g0,arm=arm,rule=rule,traj=tr,rmse=float(np.sqrt(np.mean((yt-rbf(Xt,X,g)@a)**2))))
if __name__=='__main__':
    CS=['0','0.02','0.05','0.1','0.2','0.4','1']
    J=[(s,B,gt,g0,a,r) for s in range(int(sys.argv[1])) for B in (200000,1000000) for gt,g0 in ((.15,.04),(.15,.6)) for a in ['uniform','alpha','redraw'] for r in CS]+[(s,B,.15,g0,'exact','0') for s in range(int(sys.argv[1])) for B in (200000,1000000) for g0 in (.04,.6)]
    with mp.get_context('spawn').Pool(8) as p: R=p.map(run,J,chunksize=4)
    json.dump(R,open(sys.argv[2],'w'))
    for B in (200000,1000000):
        for g0 in (.04,.6):
            for a in ['uniform','alpha','redraw']:
                print(B,g0,a,' '.join('c=%s: g %.3f err %.3f rmse %.4f |'%(c,*[np.mean([f(x) for x in R if (x['B'],x['g0'],x['arm'],x['rule'])==(B,g0,a,c)]) for f in (lambda x:x['traj'][-1],lambda x:abs(np.log(x['traj'][-1]/.15)),lambda x:x['rmse'])]) for c in CS))
