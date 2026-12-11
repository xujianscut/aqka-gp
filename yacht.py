import os
os.environ['OMP_NUM_THREADS']='1'
import json,data,numpy as np
from multiprocessing import Pool
from sklearn.datasets import fetch_openml
import functools
def job(a):
    from core import run
    data.raw.cache_clear(); data.raw=lambda n:np.load('/tmp/yacht_xy.npz')['X'] if 0 else (Z['X'],Z['y'])
    return run(a)
d=fetch_openml('yacht_hydrodynamics',version=1,as_frame=True,parser='auto').data
Z=dict(X=d.iloc[:,:-1].to_numpy(float),y=d.iloc[:,-1].to_numpy(float))
class R:
    def __call__(s,n): return Z['X'],Z['y']
    def cache_clear(s): pass
data.raw=R()
from core import run
print(Z['X'].shape)
res=[run(('yacht',s,B,None)) for s in range(40) for B in [200000,1000000,5000000,20000000]]
json.dump(res,open('yacht.json','w'))
