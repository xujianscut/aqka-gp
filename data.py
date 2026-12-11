import numpy as np, sys, functools
from core import rbf
from sklearn.preprocessing import StandardScaler
@functools.lru_cache(None)
def raw(n):
    from sklearn.datasets import fetch_openml,fetch_california_housing
    if n=='california': d=fetch_california_housing(); return d.data,d.target
    d=fetch_openml({'energy':'energy_efficiency','concrete':'Concrete_Data','kin8nm':'kin8nm'}[n],version=1,as_frame=True,parser='auto')
    if n=='energy': return d.data.to_numpy(float),np.asarray(d.target,float)
    return d.data.iloc[:,:-1].to_numpy(float),d.data.iloc[:,-1].to_numpy(float)
def zz_state(x,kind):
    """q-qubit reps=2 feature-map statevector (checked against qiskit in check_qiskit.py)"""
    q=len(x); N=2**q; b=((np.arange(N)[:,None]>>np.arange(q))&1)
    H=np.array([[1,1],[1,-1]])/np.sqrt(2)
    def lay(s,U):
        s=s.reshape([2]*q)
        for k in range(q): s=np.moveaxis(np.tensordot(U,s,axes=(1,q-1-k)),0,q-1-k)
        return s.reshape(-1)
    pairs=[(i,j) for i in range(q) for j in range(i+1,q)] if kind!='linear' else [(i,i+1) for i in range(q-1)]
    ph=sum(2*x[i]*b[:,i] for i in range(q))+sum(2*(np.pi-x[i])*(np.pi-x[j])*(b[:,i]^b[:,j]) for i,j in pairs)
    s=np.zeros(N,complex); s[0]=1
    for _ in range(2): s=np.exp(1j*ph)*lay(s,H)
    return s
def qk(X1,X2,kind):
    if kind=='pauliy':
        from qiskit.circuit.library import PauliFeatureMap
        from qiskit.quantum_info import Statevector
        fm=PauliFeatureMap(feature_dimension=4,reps=2,paulis=['Y','YY','ZZ']); f=lambda x: np.asarray(Statevector(fm.assign_parameters(list(x))).data)
    else: f=lambda x: zz_state(x,kind)
    A=np.array([f(x) for x in X1]); C=np.array([f(x) for x in X2]); return np.clip(np.abs(A.conj()@C.T)**2,0,1)
def get(name,seed):
    if name in('dense','sparse'):
        rng=np.random.default_rng(seed)
        if name=='dense':
            X=rng.standard_normal((280,6)); L=np.linalg.cholesky(rbf(X,X,.1)+1e-6*np.eye(280)); f=L@rng.standard_normal(280); y=f+.3*rng.standard_normal(280)
            return rbf(X[:200],X[:200],.1),rbf(X[200:],X[:200],.1),y[:200],y[200:]
        X=StandardScaler().fit_transform(rng.standard_normal((280,6))); idx=rng.choice(200,size=15,replace=False); c=np.zeros(200); c[idx]=rng.standard_normal(15)
        K=rbf(X[:200],X[:200],.1); Ks=rbf(X[200:],X[:200],.1); return K,Ks,K@c+.3*rng.standard_normal(200),Ks@c+.3*rng.standard_normal(80)
    if name[0]=='Q':   # Q_kind_n
        _,kind,n=name.split('_'); n=int(n); rng=np.random.default_rng(seed); X=rng.uniform(0,np.pi,size=(n+30,4))
        dep=lambda K:.95*K+.025
        K=dep(qk(X[:n],X[:n],kind)); Ks=dep(qk(X[n:],X[:n],kind)); na={20:5,50:6}.get(n,max(5,n//10))
        idx=rng.choice(n,size=na,replace=False); c=np.zeros(n); c[idx]=rng.standard_normal(na)
        return K,Ks,K@c+.3*rng.standard_normal(n),Ks@c+.3*rng.standard_normal(30)
    Xa,ya,Xb,yb=tab(name,seed); Z=np.vstack([Xa,Xb]); d2=((Z[:,None]-Z[None])**2).sum(-1)[np.triu_indices(len(Z),1)]; g=1/np.median(d2)
    return rbf(Xa,Xa,g),rbf(Xb,Xa,g),ya,yb
def tab(name,seed):
    X,y=raw(name); i=np.random.default_rng(seed).permutation(len(X))[:300]; a,b=i[:200],i[200:]
    sx=StandardScaler().fit(X[a]); sy=StandardScaler().fit(y[a][:,None])
    return sx.transform(X[a]),sy.transform(y[a][:,None]).ravel(),sx.transform(X[b]),sy.transform(y[b][:,None]).ravel()
