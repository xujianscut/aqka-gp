import os
os.environ['OMP_NUM_THREADS']='1';os.environ['VECLIB_MAXIMUM_THREADS']='1'
import json,sys
from multiprocessing import Pool
from core import run
if __name__=='__main__':
    ns=int(sys.argv[2]); kind=sys.argv[1]
    if kind=='classic':
        import data
        for n in ['energy','concrete','kin8nm','california']: data.raw(n)
        T=[(n,s,B,None) for n in ['dense','sparse','energy','concrete','kin8nm','california'] for s in range(ns) for B in [200000,1000000,5000000,20000000]]
    else: T=[(n,s,m,None) for n,ms in [('Q_full_50',(50,200)),('Q_linear_50',(50,200)),('Q_pauliy_50',(50,200)),('Q_full_20',(50,128)),('Q_full_40',(50,100)),('Q_full_80',(50,100)),('Q_full_120',(50,100))] for s in range(ns) for m in ms]
    with Pool(12) as p: R=p.map(run,T,chunksize=2)
    json.dump(R,open(sys.argv[3],'w')); print(len(R))
