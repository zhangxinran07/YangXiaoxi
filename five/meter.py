"""Station-only measurements and independent small-signal checks, MW and Mvar."""
import argparse
import json
import numpy as np
import pandas as pd
from design import ROOT, BUSES, OUT, motor

RAW = ROOT/'local'/'single50'
Z, I = motor('C')[28], motor('C')[30]
assert abs(Z+I-1.)<1e-10


def dynamic(t, u):
    # Linearization about unity normalized voltage, constant workload and shaft speed.
    # UPS voltage and current filters; VFD current and dc-link energy feedback.
    state = np.zeros(4)
    result = np.zeros(len(t))
    def f(x, v):
        a, b, i, e = x
        return np.array([(v-a)/.02, (-a-b)/.02, (-v-3*e-i)/.008, (v+i)/.04])
    for k, v in enumerate(u):
        result[k] = .6*(v+state[1])+.2*(v+state[2])+.05*(2*Z+I)*v
        if k+1<len(t) and t[k+1]-t[k]>.0001:
            a = f(state, v)
            state += .0005*(a+f(state+.001*a, u[k+1]))
    return result


def pack(tag,b):
    # Archive only voltage, station totals and reference non-motor injection.
    meta = json.loads((RAW/tag/'meta.json').read_text())
    assert meta['base_hz']==50 and meta['terminals'][str(b-100)]==b
    with np.load(RAW/tag/'trace.npz') as x:
        t = x['t']
        v = x[f'V{b}']
        assert np.max(abs(v-x[f'GRID{b}']))<1.e-6
        assert min(x[f'ON{b}_2'].min(), x[f'ON{b}_4'].min())>.999
        loads = np.stack([(x[f'P{b}'+lid]+1j*x[f'Q{b}'+lid])*100
                          for lid in ('','_4','_5','_6','_7')])
        for j, label in enumerate('AB'):
            assert abs(loads[j+2,0].real/x[f'RAT{label}{b}'][0]-.75)<1e-5
        y = loads.sum(axis=0)
        residual = loads[[0,1,4]].sum(axis=0)
        assert np.max(abs(residual.imag))<1e-5
        assert abs(y[0].real-meta['mw'][BUSES.index(b-100)])<.002
        frame = pd.DataFrame(dict(t_s=t,vm_pu=v,va_deg=x[f'TH{b}'],p_mw=y.real,q_mvar=y.imag))
    # Average discontinuities at simultaneous left/right observations before reporting.
    frame.groupby('t_s',as_index=False).mean().to_csv(RAW/tag/f'bus{b}.csv',index=False)
    return np.stack([t,v,frame.va_deg,y.real,y.imag,residual.real,residual.imag])


def sample(data):
    t,v,angle,p,q,pr,qr=data
    y=p+1j*q
    residual=pr+1j*qr
    motors=y-residual
    u = v/v[0]-1
    use = (t>=2.)&(t<12.)&(np.r_[np.diff(t),1.]>.0001)
    p0 = y[0].real
    d = (residual.real-residual.real[0])/p0
    return dict(base=p0,vmin=v.min(),vmax=v.max(),q_max=abs(residual.imag).max(),
                X=np.c_[np.ones(len(t)),u,u*u][use],d=d[use],
                zip=.05*((2*Z+I)*u+Z*u*u)[use],dyn=dynamic(t,u)[use],
                motor_std=np.std(motors.real[use]),residual_std=np.std(residual.real[use]))


def evaluate(traces):
    rows = []
    for source in BUSES:
        b = source+100
        for tag in ('train','test'):
            a = sample(traces[f'{tag}_{b}'])
            x,d = a['X'],a['d']
            if tag=='train':
                coeff = np.linalg.lstsq(x,d,rcond=None)[0]
            row = dict(bus=b,case=tag,**{k:v for k,v in a.items() if np.isscalar(v)})
            for k,pred in [('steady',a['zip']),('fitted',x@coeff),('linear_dynamic',a['dyn'])]:
                row[k+'_rmse_MW']=a['base']*np.sqrt(np.mean((pred-d)**2))
            rows.append(row)
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true',help='Refresh offline data from PSS/E runs')
    args=parser.parse_args()
    archive=OUT/'single_meter.npz'
    if args.pack:
        traces={f'{tag}_{b+100}':pack(tag,b+100) for b in BUSES for tag in ('train','test')}
        np.savez_compressed(archive,**traces)
    with np.load(archive) as traces:
        df=evaluate(traces)
    print(df.round(6).to_string(index=False))
    df.to_csv(OUT/'single_meter.csv',index=False)
