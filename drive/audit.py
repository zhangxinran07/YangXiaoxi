"""Offline archive, conservation checks and grid metrics. No PSS/E required."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from xvfd import DEFAULTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'reference'/'drive'
sys.path.insert(0,str(ROOT/'hybrid'))
from results import signals, BUSES, sustained, intervals

DATA = OUT/'signals.npz'


def jobs():
    return [j for group in ('compare','sensitivity','verify','overlap')
            for j in json.loads((HERE/f'{group}.json').read_text('utf-8-sig'))]


def pack():
    OUT.mkdir(exist_ok=True,parents=True)
    items = {}
    for job in jobs():
        tag = job['tag']
        base = ROOT/'local'/'drive'/tag
        c = json.loads((base/'meta.json').read_text())
        assert c['plan']=='C' and c['policy']=='split' and c['torque']=='mixed'
        assert all(c[k]==v for k,v in dict(dt=job.get('dt',.002),end=job.get('end',32),
                   ms=job.get('ms',80),amp=job.get('amp',30000),fault_bus=job.get('bus',16)).items())
        with np.load(base/'trace.npz') as f:
            z = dict(f)
        x = signals(z,c)
        assert c['errP']<.02 and c['errQ']<.02
        c['drive'] = None
        if 'drive' in job:
            c['drive'] = dict(DEFAULTS, **job['drive'])
            dyr = (base/'sites.dyr').read_text().splitlines()
            lines = [dyr[n+1] for n,line in enumerate(dyr) if 'XVFDBL' in line]
            assert len(lines)==3 and all(np.allclose(list(map(float,line.split()[:-1])),
                                                     list(c['drive'].values())) for line in lines)
            for b in BUSES:
                for k in ('IG','ED','WD','TD','VF'):
                    name = f'{k}{b}_4'
                    x[name] = z[name]
        fields = ['t','df']
        for b in BUSES:
            fields += [f'{k}{b}' for k in ('V','WA','FRA')]
            fields += [f'{k}{b}_{lid}' for k in ('P','ON') for lid in ('2','4')]
            fields += [f'Q{b}_5',f'Q{b}_4']
            if c['drive']:
                fields += [f'{k}{b}_4' for k in ('IG','ED','WD','TD','VF')]
        t = x['t']
        keep = (t>=1.94)&(t<=6.01)
        keep[::round(.02/c['dt'])] = True
        keep[-1] = True
        for name in fields:
            if name.startswith('ON'):
                ii = np.flatnonzero(np.diff(x[name]>0))
                keep[ii] = keep[ii+1] = True
        c['fields'] = fields
        items[tag+'_meta'] = json.dumps(c)
        items[tag] = np.stack([x[k][keep] for k in fields]).astype('f4')
    np.savez_compressed(DATA,**items)


def read(tag):
    with np.load(DATA,allow_pickle=False) as a:
        c = json.loads(str(a[tag+'_meta']))
        return dict(zip(c['fields'],a[tag].astype(float))),c


def balance(t,p,e,w,torque,d):
    tl = np.maximum(0,w)**d['alpha']*np.clip(w/.02,0,1)
    def residual(rate,energy):
        integral = np.cumsum(.5*(rate[1:]+rate[:-1])*np.diff(t))
        return 1000*np.max(abs(integral-(energy[1:]-energy[0])))
    return (residual(p-torque*w,d['Tdc']*e),
            residual((torque-tl)*w,d['H']*w*w))


def summary(tag):
    x,c = read(tag)
    t = x['t']
    sel = (t>=1.96)&(t<5.99)
    fault = (t>=1.99)&(t<6)
    # The solver writes both sides of each switching event with the same time.
    times = t[1:][np.diff(t)==0]
    clear = times[-1] if c['amp'] else 2.
    if c['amp']:
        assert abs(clear-2-c['ms']/1000)<.0021
    post = (t>clear)&(t<=clear+.25)
    recovery = (t>clear)&(t<=clear+1.)
    def mean250(y):
        at = np.linspace(clear,clear+.25,501)
        return np.trapz(np.interp(at,t,y),at)/.25
    v = np.min([x[f'V{b}'] for b in BUSES],axis=0)
    freq = 60+x['df']
    off = {k:0. for k in ('2','4')}
    rows = []
    for b,mw in zip(BUSES,c['mw']):
        for k,f in [('2',.6),('4',.2)]:
            if np.any(x[f'ON{b}_{k}'][fault]<=0):
                off[k] += mw*f
        p0 = mw*.2
        def drive(k):
            return x[f'{k}{b}_4']
        p = drive('P')
        on = drive('ON')
        assert abs(p[0]-p0)<.002
        stalled = max((z-a for a,z in intervals(t,fault&(x[f'WA{b}']<.01)&
                                                (x[f'FRA{b}']>.001))),default=0.)
        row = dict(case=tag,bus=b,MW=p0,Vmin=x[f'V{b}'][fault].min(),
                   off_s=t[on<=0][0] if min(on)<=0 else np.nan,
                   peak_MW=p[post].max(),mean_MW=mean250(p),peak1s_MW=p[recovery].max(),
                   WA_near_zero_ms=1000*stalled)
        d = c['drive']
        if d:
            i,e,w,te = map(drive,('IG','ED','WD','TD'))
            dc,shaft = balance(t[sel],p[sel]/p0,e[sel],w[sel],te[sel],d)
            row.update(Imax=i.max(),Vdc_min=np.sqrt(e.min()),w_clear=w[t<=clear][-1],
                       w_min=w[fault].min(),torque_peak=te[post].max(),
                       P_error_pu=max(abs(p/p0-x[f'V{b}']*i/x[f'V{b}'][0])),
                       dc_error_ms=dc,shaft_error_ms=shaft)
        rows.append(row)
    total = sum(x[f'P{b}_4'] for b in BUSES)
    peak = np.flatnonzero(recovery)[total[recovery].argmax()]
    wa = x['WA21']
    wa95 = sustained(t,wa>=.95*wa[0],clear) if min(wa[fault])<.95*wa[0] else np.nan
    grid = dict(case=tag,dt_ms=c['dt']*1000,end_s=c['end'],UPS_off_MW=off['2'],VFD_off_MW=off['4'],
                Vmin=v[fault].min(),V90_ms=1000*(sustained(t,v>=.9,clear)-clear) if c['amp'] else np.nan,
                V100=np.interp(clear+.1,t,v),fmax=freq[fault].max(),fmin=freq[fault].min(),
                WECC_Qmax=sum(x[f'Q{b}_5'] for b in BUSES)[post].max(),
                WA21_return_ms=1000*(wa95-clear),VFD_peak1s_MW=total[peak],
                peak_ms=1000*(t[peak]-clear) if total[peak]>.001 else np.nan,
                VFD_peak_MW=total[post].max(),
                UPS_end_MW=round(sum(x[f'P{b}_2'][-1] for b in BUSES),5))
    return grid,rows


if __name__=='__main__':
    if '--pack' in sys.argv:
        pack()
    grid,branches = [],[]
    for job in jobs():
        g,r = summary(job['tag'])
        grid.append(g)
        branches.extend(r)
    for name,rows in [('grid',grid),('branches',branches)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,float_format='%.8g')
