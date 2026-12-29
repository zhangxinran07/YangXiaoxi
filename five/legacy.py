"""Does the existing constant-torque objective transfer? A fit diagnostic, not an LF estimator."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from metrics import OUT, read
from design import ROOT

sys.path.insert(0,str(ROOT))
from identification import target_con


def samples(tag):
    x,_ = read(tag)
    t = x['t']
    # Use the last sample at each repeated switching instant and a uniform grid.
    keep = (t>=1.91)&(t<3.65)&np.r_[np.diff(t)>0,True]
    u = np.arange(1.92,3.6,.001)
    cols = [x['V21'],np.rad2deg(np.unwrap(np.deg2rad(x['angle21']))),
            x['MPA21']+x['ZIP21'],x['MQA21']]
    return np.column_stack([u]+[np.interp(u,t[keep],a[keep]) for a in cols])


def score(params,a):
    # The legacy objective discards 100 samples and refits static terms on each window.
    with np.errstate(over='ignore',invalid='ignore'):
        loss = target_con(params,a,.001)
    return np.sqrt(loss*len(a)/(len(a)-100)) if loss<1e25 else np.nan


def run():
    for kind in ('wecc','five'):
        train = samples('Sfine_'+kind)
        test = samples('Lfine_'+kind)
        with np.errstate(over='ignore',invalid='ignore'):
            fits = [minimize(target_con,start,args=(train,.001),
                             method='Nelder-Mead',bounds=[(10,80),(3,30),(.05,.8),(0,1)],
                             options={'maxiter':1200})
                    for start in ([40.,10.,.20,.60],[65.,16.,.10,.45],[60.,8.,.45,.30])]
        res = min(fits,key=lambda r:r.fun)
        check=score(res.x,test)
        yield dict(kind=kind,success=res.success,a=res.x[0],b=res.x[1],H2=res.x[2],
                   scale=res.x[3],S_score=score(res.x,train),L_score=check,L_valid=np.isfinite(check))


if __name__=='__main__':
    df=pd.DataFrame(run())
    df.to_csv(OUT/'legacy.csv',index=False,float_format='%.9g')
    print(df.to_string(index=False))
