"""Rebuild public diagnostics from synthetic IEEE39 trajectories, without PSS/E."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

from model import ROOT, RAW, OUT, BUSES, parts

HERE = Path(__file__).resolve().parent
DATA = OUT / 'grid.npz'
BATCHES = ['probe','compare','verify']


def jobs():
    return [job for batch in BATCHES
            for job in json.loads((HERE/f'{batch}.json').read_text('utf-8-sig'))]


def derive(raw, c):
    t = raw['t']
    assert min(np.diff(t))>=0 and max(np.diff(t))<1.1*c['dt']
    assert abs(t[-1]-c['end'])<.02
    assert all(np.isfinite(x).all() for x in raw.values())
    # All ten GENTPJU1 records in this case use H=3.2 s. Exclude the three inverters.
    assert c['bus'][:10] == list(range(30,40))
    speed = np.stack([raw[f'SPD{i}'] for i in range(30,40)])*60
    angles = np.stack([raw[f'ANG{i}'] for i in range(30,40)])
    angles = np.rad2deg(np.unwrap(np.deg2rad(angles),axis=1))
    x = dict(t=t,coi_Hz=60+np.average(speed,axis=0,weights=c['MBASE'][:10]),
             spread_Hz=np.ptp(speed,axis=0),angle_deg=np.ptp(angles,axis=0),
             delta_mHz=(speed[8]-speed[4])*1000,line_MW=raw['L16_17'])
    for k in range(10):
        x[f'df{k+30}'] = speed[k]
        x[f'angle{k+30}'] = angles[k]-angles[0]
    checks = []
    pre = (t>=1)&(t<1.95)
    for b,p0 in zip(BUSES,c['mw']):
        x[f'V{b}'] = raw[f'V{b}']
        x[f'BG{b}'] = raw[f'BG{b}']*100
        for lid,fraction in parts(c['strategy']):
            tag = f'{b}_{lid}'
            power = 100*raw[('P' if lid=='2' else 'C')+str(b)]
            q = 100*raw[('Q' if lid=='2' else 'QC')+str(b)]
            ir = raw['IR'+tag]
            checks.append((abs(power[pre].mean()-fraction*p0),abs(q).max(),
                           abs(100*x[f'V{b}']*ir-power).max()))
            x['P'+tag] = power
            for label in ('ON','VF'):
                x[label+tag] = raw[label+tag]
    c['max_init_MW'],c['max_Q_Mvar'],c['port_err_MW'] = map(float,np.max(checks,axis=0))
    return x


def pack():
    # Keep full time resolution through clearing, plus transitions and extrema outside it.
    arrays = {}
    for j in jobs():
        name = j['tag']
        p = RAW/name
        c = json.loads((p/'meta.json').read_text())
        assert all(c[k] == v for k,v in j.items())
        with np.load(p/'trace.npz',allow_pickle=False) as a:
            x = derive(dict(a),c)
        t = x['t']
        keep = (t>=1.90)&(t<=2.6)
        keep[::round(.02/c['dt'])] = True
        keep[-1] = True
        for label,v in x.items():
            if label.startswith('ON'):
                for flag in (v<=0,v>=1):
                    i = np.flatnonzero(np.diff(flag))
                    keep[i] = keep[i+1] = True
            if label.startswith('VF'):
                for level in (.6,.7,.75,.9,1.05,1.10):
                    i = np.flatnonzero(np.diff(v<level))
                    keep[i] = keep[i+1] = True
        total = sum(v for k,v in x.items() if k.startswith('P'))
        windows = [(0,2),(2,7),(7,32),(30,32.1),(2.3,7),(3,7)]
        ramps = [t[i+1] for label,v in x.items() if label.startswith('ON')
                 for i in np.flatnonzero((v[:-1]<=0)&(v[1:]>0))]
        if ramps:
            windows.append((min(ramps),32))
        for lo,hi in windows:
            idx = np.flatnonzero((t>=lo)&(t<hi))
            keep[idx[0]] = keep[idx[-1]] = True
            for v in list(x.values())+[total]:
                keep[idx[v[idx].argmin()]] = keep[idx[v[idx].argmax()]] = True
        # Publish the ten machine channels so all speed and angle metrics can be rederived.
        for k in ('coi_Hz','spread_Hz','angle_deg','delta_mHz'):
            del x[k]
        c['fields'] = list(x)
        arrays[name] = np.stack([v[keep] for v in x.values()]).astype(np.float32)
        arrays[name+'_meta'] = json.dumps(c)
    np.savez_compressed(DATA,**arrays)


def read(name):
    with np.load(DATA,allow_pickle=False) as a:
        c = json.loads(str(a[name+'_meta']))
        x = dict(zip(c['fields'],a[name].astype(float)))
    df = np.stack([x[f'df{i}'] for i in range(30,40)])
    x['coi_Hz'] = 60+np.average(df,axis=0,weights=c['MBASE'][:10])
    x['spread_Hz'] = np.ptp(df,axis=0)
    x['angle_deg'] = np.ptp([x[f'angle{i}'] for i in range(30,40)],axis=0)
    x['delta_mHz'] = (df[8]-df[4])*1000
    x['total'] = sum(v for k,v in x.items() if k.startswith('P'))
    return x,c


def summarize(name):
    x,c = read(name)
    t = x['t']
    pre = (t>=1)&(t<1.95)
    shock = (t>=2)&(t<7)
    recovery = (t>=7)&(t<32)
    tail = t>=30
    f = x['coi_Hz']
    p = x['total']
    def first(mask):
        return float(t[mask][0]) if mask.any() else np.nan
    def value(a,s):
        return a[np.searchsorted(t,s)]
    key = dict(case=name,strategy=c['strategy'],dt_ms=1000*c['dt'],
               fault='+'.join(f'{b}/{mvar}' for b,mvar in c['faults']) or 'none',
               duration_ms=c['duration']*1000 if c['faults'] else 0)
    rows = []
    for b,p0 in zip(BUSES,c['mw']):
        for lid,fraction in parts(c['strategy']):
            tag = f'{b}_{lid}'
            on = x['ON'+tag]
            vf = x['VF'+tag]
            off = first(on<=0)
            start = first((t>off)&(on>0))
            high = 1.10 if c['strategy'] in ('wide','wide_fast') else 1.05
            low = .9 if lid=='2' else .75
            before = (t>=off)&(t<start)&((vf<low)|(vf>high))
            inside = t[np.flatnonzero(before)[-1]+1] if before.any() else np.nan
            rows.append(dict(case=name,bus=b,load='UPS' if lid=='2' else 'VFD',
                             rated_MW=p0*fraction,min_V=x[f'V{b}'].min(),min_filtered_V=vf.min(),
                             cease_s=off,window_s=inside,ramp_s=start,full_s=first((t>off)&(on>=1)),
                             power_3s_MW=value(x['P'+tag],3),end_MW=x['P'+tag][-1],
                             end_fraction=on[-1]))
    off = [r for r in rows if np.isfinite(r['cease_s'])]
    starts = [r['ramp_s'] for r in off if np.isfinite(r['ramp_s'])]
    ramp = (t>=min(starts,default=np.inf))&(t<32)
    v = np.stack([x[f'V{b}'] for b in BUSES])
    bg = sum(x[f'BG{b}'] for b in BUSES)
    # Online fractions separate enabled capacity from actual low-voltage P and current control.
    stats = dict(**key,ups_off=sum(r['load']=='UPS' for r in off),
                 vfd_off=sum(r['load']=='VFD' for r in off),
                 off_MW=sum(r['rated_MW'] for r in off),
                 off_window_ms=1000*np.ptp([r['cease_s'] for r in off]) if off else np.nan,
                 ramp_first_s=min(starts,default=np.nan),ramp_last_s=max(starts,default=np.nan),
                 load_3s_MW=value(p,3),load_end_MW=p[-1],
                 background_3s_change_MW=value(bg,3)-bg[pre].mean(),
                 freq_peak_Hz=f[shock].max(),freq_peak_s=t[shock][f[shock].argmax()],
                 freq_min_7_32_Hz=f[recovery].min(),freq_min_s=t[recovery][f[recovery].argmin()],
                 freq_end_Hz=f[-1],max_angle_deg=x['angle_deg'][shock].max(),
                 max_angle_7_32_deg=x['angle_deg'][recovery].max(),
                 speed_spread_peak_mHz=1000*x['spread_Hz'][shock].max(),
                 speed_spread_7_32_mHz=1000*x['spread_Hz'][recovery].max(),
                 speed_spread_tail_mHz=1000*x['spread_Hz'][tail].max(),
                 peak_38_34_mHz=abs(x['delta_mHz'][shock]).max(),
                 max_V_after_2p3=v[:,(t>=2.3)&(t<7)].max(),min_V_recovery=v[:,recovery].min(),
                 min_V_since_ramp=v[:,ramp].min() if starts else np.nan,
                 spread_since_ramp_mHz=x['spread_Hz'][ramp].max()*1000 if starts else np.nan,
                 freq_min_since_ramp_Hz=f[ramp].min() if starts else np.nan,
                 min_V_end=v[:,-1].min(),max_V_end=v[:,-1].max())
    check = dict(case=name,pre_freq_err_mHz=1000*abs(f[pre]-60).max(),
                 init_err_MW=c['max_init_MW'],Q_Mvar=c['max_Q_Mvar'],
                 port_err_MW=c['port_err_MW'],end_s=t[-1])
    return stats,rows,check


def report():
    cases,events,checks = [],[],[]
    for j in jobs():
        stats,rows,check = summarize(j['tag'])
        cases.append(stats)
        events.extend(rows)
        checks.append(check)
    for filename,data in [('grid',cases),('events',events),('checks',checks)]:
        pd.DataFrame(data).to_csv(OUT/f'{filename}.csv',index=False,float_format='%.10g',lineterminator='\n')


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if '--pack' in sys.argv:
        pack()
    report()
