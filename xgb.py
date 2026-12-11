import sys; sys.path.insert(0,'.')
import numpy as np, data, xgboost as xgb, json
from sklearn.model_selection import GridSearchCV
from core import *
out={}
for n in ['energy','concrete','kin8nm','california']:
    r=[]
    for s in range(40):
        a,ya,b,yb=data.tab(n,s)
        g=GridSearchCV(xgb.XGBRegressor(n_estimators=300,subsample=.8,n_jobs=1,random_state=s),{'max_depth':[2,4,6],'learning_rate':[.03,.1],'min_child_weight':[1,5]},cv=5,scoring='neg_mean_squared_error',n_jobs=12).fit(a,ya)
        r.append(float(np.sqrt(np.mean((g.predict(b)-yb)**2))))
    out[n]=r; print(n,round(np.mean(r),3),round(np.mean(r[:10]),3),flush=True)
json.dump(out,open('xgb.json','w'))
