"""Recompute case and motor diagnostics without importing the PSS/E runtime."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from site_models import BUSES, RAW, OUT, shares

HERE = Path(__file__).resolve().parent
BATCHES = ('probe','screen','compare','verify','isolate')
DATA = OUT/'signals.npz'


def jobs():
    return [j for batch in BATCHES for j in json.loads((HERE/f'{batch}.json').read_text('utf-8-sig'))]


def signals(z,c):
    t = z['t']
    assert np.diff(t).min()>=0 and np.diff(t).max()<=1.1*c['dt']
    assert abs(t[-1]-c['end'])<.02 and all(np.isfinite(v).all() for v in z.values())
    assert c['bus'][:10] == list(range(30,40))
    df = np.stack([60*z[f'SPD{g}'] for g in range(30,40)])
    angles = np.rad2deg(np.unwrap(np.deg2rad([z[f'ANG{g}'] for g in range(30,40)]),axis=1))
    x = dict(t=t,df=np.average(df,axis=0,weights=c['MBASE'][:10]),
             spread=np.ptp(df,axis=0),angle=np.ptp(angles,axis=0))
    pre = (t>=1)&(t<1.95)
    err = []
    for b,p0 in zip(BUSES,c['mw']):
        x[f'V{b}'] = z[f'V{b}']
        x[f'BG{b}'] = 100*z[f'BG{b}']
        for lid,frac in shares(c['plan']).items():
            key = f'{b}_{lid}'
            for k in ('P','Q'):
                x[k+key] = 100*z[k+(str(b) if lid=='2' else key)]
            err.append([abs(x['P'+key][pre].mean()-p0*frac),abs(x['Q'+key][pre].mean())])
            if lid!='5':
                x['ON'+key] = z['ON'+key]
                if lid=='2':
                    x['VF'+key] = z['VF'+key]
            elif c['torque']!='static':
                for typ in 'ABC':
                    suffix = f'{typ}{b}'
                    x['W'+suffix] = 1+z['W'+suffix]
                    for prefix in ('FR','TE','TL','MP','MQ'):
                        x[prefix+suffix] = z[prefix+suffix]*(100 if prefix in ('MP','MQ') else 1)
    c['errP'],c['errQ'] = map(float,np.max(err,axis=0))
    return x


def pack():
    entries = {}
    for j in jobs():
        tag = j['tag']
        p = RAW/tag
        c = json.loads((p/'meta.json').read_text())
        assert all(c['fault_bus' if k=='bus' else k]==v for k,v in j.items())
        with np.load(p/'trace.npz',allow_pickle=False) as z:
            x = signals(dict(z),c)
        t = x['t']
        # Retain native samples throughout fault, zero speed and reacceleration.
        keep = (t>=1.95)&(t<=3.6)
        keep[::round(.02/c['dt'])] = True
        keep[-1] = True
        for k,v in x.items():
            if k.startswith('ON'):
                for flag in (v<=0,v>=1):
                    i = np.flatnonzero(np.diff(flag))
                    keep[i] = keep[i+1] = True
            if k.startswith('VF'):
                i = np.flatnonzero(np.diff(v>1.10))
                keep[i] = keep[i+1] = True
        for lo,hi in [(0,2),(2,7),(7,32),(30,32.1)]:
            ii = np.flatnonzero((t>=lo)&(t<hi))
            if not len(ii):
                continue
            for k,v in x.items():
                if k.startswith(('W','V','FR','ON','Q','df','angle','spread')):
                    keep[ii[v[ii].argmin()]] = keep[ii[v[ii].argmax()]] = True
        c['fields'] = list(x)
        entries[tag+'_meta'] = json.dumps(c)
        entries[tag] = np.stack([v[keep] for v in x.values()]).astype(np.float32)
    np.savez_compressed(DATA,**entries)


def read(tag):
    with np.load(DATA,allow_pickle=False) as a:
        c = json.loads(str(a[tag+'_meta']))
        return dict(zip(c['fields'],a[tag].astype(float))),c


def intervals(t,condition):
    changes = np.diff(np.r_[False,condition,False].astype(int))
    return [(t[i],t[j-1]) for i,j in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))]


def sustained(t,condition,start):
    return next((a for a,b in intervals(t,condition&(t>=start)) if b-a>=.09999),np.nan)


def summary(tag):
    x,c = read(tag)
    t = x['t']
    clear = 2+c['ms']*.001
    pre = (t>=1)&(t<1.95)
    shock = (t>=2)&(t<7)
    post = (t>=clear+.005)&(t<clear+1)
    late = (t>=7)&(t<32)
    def first(flag):
        return t[flag][0] if flag.any() else np.nan
    def sample(y,sec):
        return y[np.searchsorted(t,sec)]
    def total(prefix):
        return sum((v for k,v in x.items() if k.startswith(prefix)),np.zeros_like(t))
    v = np.min([x[f'V{b}'] for b in BUSES],axis=0)
    f = 60+x['df']
    rows,events = [],[]
    for b,p0 in zip(BUSES,c['mw']):
        for lid,frac in shares(c['plan']).items():
            if lid=='5':
                continue
            key = f'{b}_{lid}'
            on = x['ON'+key]
            off = first(on<=0)
            start = first((t>off)&(on>0))
            trips = t[1:][(on[:-1]>0)&(on[1:]<=0)]
            restarts = t[1:][(on[:-1]<=0)&(on[1:]>0)]
            hi = first(x['VF'+f'{b}_{lid}']>1.10) if lid=='2' else np.nan
            high_ms = np.nan
            if lid=='2':
                high_ms = 1000*max((b1-a1 for a1,b1 in intervals(t,x['VF'+key]>1.10)),default=0)
            events.append(dict(case=tag,bus=b,branch='UPS' if lid=='2' else 'VFD',
                               initial_MW=p0*frac,off_s=off,start_s=start,over110_s=hi,longest_over110_ms=high_ms,off_count=len(trips),
                               second_off_s=trips[1] if len(trips)>1 else np.nan,
                               second_start_s=restarts[1] if len(restarts)>1 else np.nan,
                               full_s=first((t>off)&(on>=1)),end_MW=x[f'P{b}_{lid}'][-1]))
        for typ in 'ABC':
            key = f'{typ}{b}'
            if 'W'+key not in x:
                continue
            w,fr,te,tl = [x[k+key] for k in ('W','FR','TE','TL')]
            w0 = w[pre].mean()
            ix = np.flatnonzero(shock)
            i = ix[w[shock].argmin()]
            a,z = max(intervals(t,shock&(w<=.01)&(fr>.001)),key=lambda ab:ab[1]-ab[0],default=(0,0))
            back = sustained(t,w>=.95*w0,max(clear,t[i])) if w[i]<.95*w0 else np.nan
            rows.append(dict(case=tag,bus=b,motor=typ,initial_MW=x['MP'+key][pre].mean(),
                             w0=w0,wmin=w[i],min_s=t[i],near_zero_ms=(z-a)*1000,
                             stalled=int(z-a>=.01999),first_zero_s=a if z>a else np.nan,
                             return95_s=back,return_ms=(back-clear)*1000,end_w=w[-1],min_connected=fr.min(),
                             torque_pre=tl[pre].mean(),min_load_torque=tl[shock].min(),
                             max_net_torque_post=(te-tl)[post].max(),q_peak_Mvar=x['MQ'+key][post].max()))
    off = [e for e in events if np.isfinite(e['off_s'])]
    start = min((e['start_s'] for e in off if np.isfinite(e['start_s'])),default=np.nan)
    ret = max((r['return95_s'] for r in rows if np.isfinite(r['return95_s'])),default=np.nan)
    q = total('Q')
    # Use native times on both sides of clearing. Skip the first 5 ms for switching transients.
    axis = np.linspace(clear+.005,clear+.105,201)
    mean_q = np.trapz(np.interp(axis,t,q),axis)/.1
    ramp = (t>=start)&(t<32) if not np.isnan(start) else np.zeros_like(t,dtype=bool)
    stats = dict(case=tag,plan=c['plan'],policy=c['policy'],torque=c['torque'],dt_ms=1000*c['dt'],
                 bus=c['fault_bus'],shunt_Mvar=c['amp'],duration_ms=c['ms'] if c['amp'] else 0,end_s=c['end'],
                 ups_off_before_clear1s_MW=sum(e['initial_MW'] for e in off if e['branch']=='UPS' and e['off_s']<clear+1),
                 ups_off_MW=sum(e['initial_MW'] for e in off if e['branch']=='UPS'),
                 vfd_off_MW=sum(e['initial_MW'] for e in off if e['branch']=='VFD'),
                 first_UPS_return_s=start,last_motor95_s=ret,gap_s=start-ret,
                 motor_groups_stalled=sum(r['stalled'] for r in rows),
                 motor_MW_stalled=sum(r['initial_MW'] for r in rows if r['stalled']),
                 min_w=min((r['wmin'] for r in rows),default=np.nan),
                 V_min=v[shock].min(),V90_ms=1000*(sustained(t,v>=.9,clear)-clear),
                 V_100ms=sample(v,clear+.100),V_200ms=sample(v,clear+.200),
                 net_Q_mean_Mvar=mean_q,net_Q_peak_Mvar=q[post].max(),gross_motor_Q_peak_Mvar=total('MQ')[post].max(),
                 freq_peak_Hz=f[shock].max(),freq_peak_s=t[shock][f[shock].argmax()],
                 freq_min_initial_Hz=f[shock].min(),freq_min_initial_s=t[shock][f[shock].argmin()],
                 freq_low_late_Hz=f[late].min() if late.any() else np.nan,
                 min_V_late=v[late].min() if late.any() else np.nan,
                 min_V_ramp=v[ramp].min() if ramp.any() else np.nan,
                 first_sec_freq_Hz=f[(t>=2)&(t<clear+1)].max(),
                 max_angle_deg=x['angle'].max(),tail_spread_mHz=1000*x['spread'][t>=t[-1]-1.99].max(),
                 power_3s_MW=sample(total('P'),3),power_end_MW=total('P')[-1],freq_end_Hz=f[-1],
                 init_err_MW=c['errP'],init_err_Mvar=c['errQ'])
    return stats,rows,events


def report():
    grid,motors,events = [],[],[]
    for j in jobs():
        stats,r,e = summary(j['tag'])
        grid.append(stats)
        motors.extend(r)
        events.extend(e)
    records = {r['case']:r for r in grid}
    contrasts = []
    for ms,reference in [(80,'ride'),(460,'online')]:
        tag = f'C{ms}'
        for metric in ('V90_ms','V_200ms','first_sec_freq_Hz','net_Q_mean_Mvar'):
            tripped = records[tag][metric]-records[tag+'_static'][metric]
            online = records[tag+'_'+reference][metric]-records[tag+'_'+reference+'_static'][metric]
            contrasts.append(dict(duration_ms=ms,metric=metric,motor_minus_static_UPS_trip=tripped,
                                  motor_minus_static_UPS_online=online,difference=tripped-online))
    for filename,rows in [('grid',grid),('motors',motors),('events',events),('interaction',contrasts)]:
        pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False,float_format='%.10g',lineterminator='\n')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if '--pack' in sys.argv:
        pack()
    report()
