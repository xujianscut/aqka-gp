import numpy as np, warnings, os
warnings.filterwarnings("ignore")
def rbf(A,B,g): return np.exp(-g*np.clip((A**2).sum(1)[:,None]+(B**2).sum(1)[None]-2*A@B.T,0,None))
class Est:
    """vectorised twin of phase0.KernelEstimator (diagonal known to be 1, default 0.5)"""
    def __init__(s,K,rng):
        s.K=np.clip(K,0,1); s.n=len(K); s.iu=np.triu_indices(s.n); s.p=s.K[s.iu].copy(); s.d=s.iu[0]==s.iu[1]
        s.c=np.zeros(len(s.p)); s.t=np.zeros(len(s.p),int); s.rng=rng
    def add(s,ds):
        ds=np.asarray(ds,int); o=s.rng.binomial(ds,s.p); o=np.where(s.d,ds,o); s.c+=o; s.t+=ds
    def mat(s,v): M=np.zeros((s.n,s.n)); M[s.iu]=v; return M+np.triu(M,1).T
    def Khat(s):
        v=np.where(s.t>0,s.c/np.maximum(s.t,1),.5); v[s.d]=1.; return s.mat(v)
    def used(s): return int(s.t.sum())
    def varbar(s):   # mean over upper triangle of K(1-K)/s, as in _shot_jitter
        v=np.where(s.t>0,s.c/np.maximum(s.t,1),.5); v[s.d]=1.
        x=np.clip(v*(1-v),1e-8,.25)/np.maximum(s.t,1); x[s.t==0]=.25; return x.mean()
def uniform(K,y,B,rng,**k):
    e=Est(K,rng); m=len(e.p); d=np.full(m,B//m); r=B-(B//m)*m
    if r: d[rng.choice(m,r,replace=False)]+=1
    e.add(d); return e
def psd(K,eps=1e-4):
    w,V=np.linalg.eigh(.5*(K+K.T)); return np.clip(w,eps,None),V
def loo_jit(w,V,y,s2,grid):
    best=None; Vy=V.T@y
    for j in grid:
        iv=1/(w+s2+j); a=V@(iv*Vy); d=(V**2)@iv; r=a/d; m=np.mean(r**2)
        if best is None or m<best[0]: best=(m,j)
    return best[1]
def loo_lpd_jit(w,V,y,s2,grid):
    best=None; Vy=V.T@y
    for j in grid:
        iv=1/(w+s2+j); a=V@(iv*Vy); d=(V**2)@iv; m=np.mean(.5*a**2/d-.5*np.log(d))
        if best is None or m<best[0]: best=(m,j)
    return best[1]
MLG=np.concatenate([[0],np.logspace(-3,.7,24)])
GRID=np.concatenate([[0],np.logspace(-3,1.7,40)])
def sens_alpha(Kh,y,s2,j=0,**k):
    w,V=psd(Kh); a=V@((V.T@y)/(w+s2+j)); return np.abs(np.outer(a,a))
def sens_marg(Kh,y,s2,j=0,**k):
    w,V=psd(Kh); Ai=(V/(w+s2+j))@V.T; a=Ai@y; return np.abs(Ai-np.outer(a,a))
def sens_loo(Kh,y,s2,j=0,**k):
    w,V=psd(Kh); Ai=(V/(w+s2+j))@V.T; r=(Ai@y)/np.diag(Ai); M=np.abs(Ai)*np.abs(r)[:,None]; return M+M.T
def sens_pred(Kh,y,s2,j=0,M=None,**k):
    """exact first-order predictive weight, M from the training rows unless given"""
    w,V=psd(Kh); Ai=(V/(w+s2+j))@V.T; a=Ai@y
    if M is None: P=(V*w)@V.T; M=P@P/len(y)
    G=Ai@M@Ai; d=np.diag(G); c2=np.outer(a**2,d)+np.outer(d,a**2)+2*np.outer(a,a)*G
    return np.sqrt(np.clip(c2,0,None))
def alloc(K,y,B,rng,sens,s2,matched=False,rho=.5,rw=.1,M=None):
    e=Est(K,rng); m=len(e.p); e.add(np.bincount(rng.integers(0,m,int(rw*B)),minlength=m))
    e.add(np.full(m,max(1,int(rho*B)//m))); R=B-e.used()
    if R<=0: return e
    Kh=e.Khat(); j=0
    if matched:
        w,V=psd(Kh); j=loo_jit(w,V,y,s2,GRID)
    S=sens(Kh,y,s2,j=j,M=M); w=np.sqrt(S**2*np.clip(Kh*(1-Kh),1e-6,None)+1e-12)[e.iu]
    t=R/w.sum()*w; d=np.floor(t).astype(int); l=R-d.sum()
    if l>0: d[np.argsort(-w)[:l]]+=1
    e.add(d); return e
def evaluate(e,Ks,y,yt,s2,Kt,kss_shots,rng):
    Kh=e.Khat(); n=e.n; w,V=psd(Kh); vb=e.varbar(); Vy=V.T@y
    J={'code':min(np.sqrt(n)*vb,.5),'thy':np.sqrt(n*vb),'none':0.,'loo':loo_jit(w,V,y,s2,GRID),'lpd':loo_lpd_jit(w,V,y,s2,GRID)}
    o={'op':np.linalg.norm(Kh-Kt,2),'fro':np.linalg.norm(Kh-Kt)/np.linalg.norm(Kt)}
    wt,Vt=np.linalg.eigh(Kt); wt=np.clip(wt,0,None); L=.5*((Vt.T@y)**2/(wt+s2)).sum()+.5*np.log(wt+s2).sum()
    o['Lsig']=[float(.5*(Vy**2/(w+s2+j)).sum()+.5*np.log(w+s2+j).sum()-L) for j in MLG]
    Ksn=rng.binomial(kss_shots,np.clip(Ks,0,1))/kss_shots
    for k,j in J.items():
        eff=s2+j; a=V@(Vy/(w+eff)); mu=Ks@a; o['j_'+k]=j; o['rmse_'+k]=np.sqrt(np.mean((yt-mu)**2))
        o['rmseS_'+k]=np.sqrt(np.mean((yt-Ksn@a)**2))
        q=(Ks@V); v=np.clip(1-(q**2/(w+eff)).sum(1)+eff,1e-4,None)
        o['nlpd_'+k]=np.mean(.5*np.log(2*np.pi*v)+(yt-mu)**2/(2*v))
        A_l=.5*(Vy**2/(w+eff)).sum()+.5*np.log(w+eff).sum()
        o['mlerr_'+k]=abs(A_l-L)
    return o
def exact(Kt,Ks,y,yt,s2):
    w,V=psd(Kt,0); r=lambda j: np.sqrt(np.mean((yt-Ks@(V@((V.T@y)/(w+s2+j))))**2))
    return dict(exact=r(0),exact_loo=r(loo_jit(w,V,y,s2,GRID)),const=np.sqrt(np.mean((yt-y.mean())**2)))
ARMS={'uniform':uniform,
 'loo':lambda K,y,B,rng,s2,M: alloc(K,y,B,rng,sens_loo,s2),
 'alpha':lambda K,y,B,rng,s2,M: alloc(K,y,B,rng,sens_alpha,s2),
 'marg':lambda K,y,B,rng,s2,M: alloc(K,y,B,rng,sens_marg,s2),
 'alphaJ':lambda K,y,B,rng,s2,M: alloc(K,y,B,rng,sens_alpha,s2,True),
 'predJ':lambda K,y,B,rng,s2,M: alloc(K,y,B,rng,sens_pred,s2,True),
}
def run(args):
    name,seed,mult,data=args
    from data import get
    K,Ks,y,yt=get(name,seed); n=len(y); m=n*(n+1)//2; B=mult if mult>5000 else mult*m; s2=.09
    out=dict(name=name,seed=seed,B=int(B),**exact(K,Ks,y,yt,s2))
    for i,(a,f) in enumerate(ARMS.items()):
        rng=np.random.default_rng([seed,int(B),i]); e=f(K,y,B,rng,s2=s2,M=None)
        out[a]={k:(v if isinstance(v,list) else float(v)) for k,v in evaluate(e,Ks,y,yt,s2,K,max(1,B//m),np.random.default_rng([seed,int(B),i,9])).items()}
        assert e.used()==B or abs(e.used()-B)<=m, (a,e.used(),B)
    return out
