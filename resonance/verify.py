"""Independent ringdown fit in one physical channel, plus checks on the dynamic runs."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from identify import trace
from results import PAIR, TABLE, channels, jobs, save


def ringdown(t,y):
    # At each frequency and decay rate, eliminate amplitude, phase and drift by LS.
    def residual(v):
        ph = np.exp((-v[0]+2j*np.pi*v[1])*t)
        design = np.column_stack([ph.real,ph.imag,np.ones(len(t)),t])
        return y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    r = least_squares(residual,[.54,1.02],bounds=([0,.94],[1.5,1.12]))
    if not r.success or np.any(r.active_mask):
        raise ValueError("Failed or boundary fit")
    sigma,hz = r.x
    return dict(hz=hz,damping_pct=100*sigma/np.hypot(sigma,2*np.pi*hz),
                r2=1-r.fun@r.fun/np.sum((y-y.mean())**2))


def verify():
    summary = pd.read_csv(TABLE/'checks.csv').set_index('case')
    assert summary.index.is_unique
    assert (summary[['pmax_excess_MW','qmax_excess_Mvar','qmin_excess_Mvar']]<.01).all().all()
    assert (summary.peak_abs_site_Q_Mvar<.01).all()
    rows=[]
    for job in jobs():
        if job.get('kind')=='astr':
            continue
        key=job['tag']
        t,d,c=trace(key)
        expected = 16.+(c['duration'] if c['kind'] in ('tone','burst','ai') else .2)
        assert abs(t[-1]-expected)<.02 and key in summary.index
        for i,b in enumerate((4,20,21)):
            power=d[f'P{b}']*100
            assert max(abs(power[t<1.9]-c['mw'][i]))<.001
            assert max(abs(power[t>expected-13.9]-c['mw'][i]))<.001
        if c['kind']!='burst':
            continue
        assert c['filter_time']==.008
        y=channels(d,PAIR)[:,0]
        for start in (.5,1.,1.5,2.):
            mask=(t>=12+start)&(t<19)
            rows.append(dict(case=key,step_ms=c['dt']*1000,scale=c['scale'],delay=start,
                             **ringdown(t[mask]-12-start,y[mask])))
    fits=save('single_channel',rows)
    print(fits.groupby(['step_ms','scale']).median(numeric_only=True))


if __name__=='__main__':
    verify()
