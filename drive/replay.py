"""Independent RK4 replay on measured terminal voltage, for non-tripping cases."""
import numpy as np
import pandas as pd
from audit import OUT, read


def replay(tag,bus):
    x,c = read(tag)
    d = c['drive']
    assert x[f'ON{bus}_4'].min()==1
    idx = (x['t']>=1.96)&(x['t']<=3.6)
    t = x['t'][idx]
    u = x[f'V{bus}'][idx]/x[f'V{bus}'][0]
    states = np.stack([x[f'{k}{bus}_4'][idx] for k in ('IG','ED','WD','TD')],axis=1)

    def rhs(y,v):
        i,e,w,m = y
        assert w>.02 and v>.10
        gain = max(0.,min(1.,(e-d['Elo'])/(d['Ehi']-d['Elo'])))
        target = min(d['Tmax'],max(0.,1.+d['Kw']*(1.-w)))
        rect = min(d['Imax'],max(0.,(m*w+d['Ke']*(1-e))/v))
        return np.array([(rect-i)/d['Ti'], (i*v-m*w)/d['Tdc'],
                         (m-w**d['alpha'])/(2*d['H']), (gain*target-m)/d['Te']])

    y = np.ones(4)
    err = np.zeros(4)
    for j,dt in enumerate(np.diff(t)):
        # Repeated times encode fault insertion and removal. Do not smooth the jumps.
        n = max(1,int(np.ceil(dt/.00025)))
        h = dt/n
        dv = (u[j+1]-u[j])/n
        for l in range(n):
            v = u[j]+dv*l
            a = rhs(y,v)
            b = rhs(y+a*h/2,v+dv/2)
            g = rhs(y+b*h/2,v+dv/2)
            f = rhs(y+g*h,v+dv)
            y += (a+2*b+2*g+f)*h/6
        err = np.maximum(err,abs(y-states[j+1]))
    return dict(case=tag,bus=bus,max_I=err[0],max_E=err[1],max_w=err[2],max_T=err[3])


if __name__=='__main__':
    rows = [replay(tag,20) for tag in ('M1','M1_1ms','M1_05ms','Mconst')]
    rows += [replay(tag,21) for tag in ('Lthrough','Lthrough_1ms')]
    pd.DataFrame(rows).to_csv(OUT/'replay.csv',index=False,float_format='%.8g')
