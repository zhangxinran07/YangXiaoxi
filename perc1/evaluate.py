"""Recompute tables from local PSS/E runs or the compact simulated signals in git."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from station import ROOT, BUSES

sys.path.insert(0,str(ROOT/'resonance'))
import identify
from identify import modes, projection
from results import match
from verify import ringdown

BASE=ROOT/'reference'/'perc1'
RAW=ROOT/'local'/'perc1'
HERE=Path(__file__).resolve().parent
BASE.mkdir(parents=True,exist_ok=True)
DATA=BASE/'simulated.npz'


def cases():
    return [j for file in ('probe','paired','workload')
            for j in json.loads((HERE/f'{file}.json').read_text('utf-8-sig'))]


def fields(c):
    keys=['L16_17','L16_19']
    for bus in BUSES:
        keys.extend([f'{k}{bus}' for k in ('P','Q','V','BG','EXT')])
        if c['profile']!='pq':
            keys.extend([f'{k}_{bus}' for k in ('P0','ON','IP','IR','VF')])
    return keys


def pack():
    identify.RAW=RAW
    obj={}
    for j in cases():
        tag=j['tag']
        if os.getenv('YXX_USE_REFERENCE')=='1':
            raise ValueError('Unset YXX_USE_REFERENCE before packing local PSS/E runs')
        rate=100
        if j.get('kind')=='sag':
            # Retain both sides of discontinuities, including duplicate timestamps.
            c=json.loads((RAW/tag/'meta.json').read_text())
            with np.load(RAW/tag/'trace.npz') as z:
                t=z['t']
                assert np.diff(t).min()>=0 and np.diff(t).max()<1.1*c['dt']
                obj[tag+'_time']=t
                rate=0
                d={k:z[k] for k in fields(c)}
                speed=np.stack([z[k] for k in identify.SPEEDS],axis=1)*60000.
                d['relative']=speed-speed.mean(axis=1,keepdims=True)
        else:
            t,d,c=identify.trace(tag,rate)
        if c['profile']!='pq':
            with np.load(RAW/tag/'trace.npz') as z:
                c['raw_port_err_MW']=max(float(abs(100*(z[f'IR_{b}']*z[f'V{b}']-z[f'P{b}'])).max()) for b in BUSES)
        assert all(c[k]==val for k,val in j.items()),(tag,'different scenario')
        assert np.allclose(c['PGEN'],json.loads((RAW/'base'/'meta.json').read_text())['PGEN'],atol=.001,rtol=0)
        data=np.column_stack([d['relative']]+[d[k] for k in fields(c)])
        assert np.isfinite(data).all()
        obj[tag]=data.astype(np.float32)
        obj[tag+'_meta']=json.dumps(dict(c,rate=rate))
    np.savez_compressed(DATA,**obj)


def read(tag):
    with np.load(DATA,allow_pickle=False) as z:
        meta=json.loads(str(z[tag+'_meta']))
        a=z[tag].astype(float)
        t=np.arange(len(a))/meta['rate'] if meta['rate'] else z[tag+'_time']
    d={k:a[:,i+10] for i,k in enumerate(fields(meta))}
    d['relative']=a[:,:10]
    d['delta']=a[:,8]-a[:,4]
    return t,d,meta


def write(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(BASE/f'{name}.csv',index=False,float_format='%.9g',lineterminator='\n')
    return df


def extract():
    t,d,_=read('base')
    ref=min(modes(d['relative'][(t>=2.26)&(t<11)]),key=lambda m:abs(m['hz']-1.02))
    quality, fits, tones, faults, workloads, single = [],[],[],[],[],[]
    for job in cases():
        name=job['tag']
        t,d,c=read(name)
        profile=c['profile']
        kind=c['kind']
        key=dict(case=name,profile=profile,dt_ms=c['dt']*1000)
        pre=(t>=1)&(t<1.95)
        post=t>t[-1]-1
        assert np.isfinite(list(d['delta'])).all()
        dev=[]
        online=[]
        for b,mw in zip(BUSES,c['mw']):
            p=d[f'P{b}']*100
            dev.append(abs(p[pre].mean()-mw))
            if profile!='pq':
                online.append(d[f'ON_{b}'].min())
        quality.append(dict(**key,kind=kind,end_s=t[-1],max_pre_MW_err=max(dev),
              min_V20=d['V20'].min(),max_Q_Mvar=max(abs(d[f'Q{b}']).max()*100 for b in BUSES),
              max_port_err_MW=c.get('raw_port_err_MW',np.nan),min_FracOn=min(online,default=np.nan),
              pre_peak_mHz=abs(d['delta'][pre]).max(),peak_mHz=abs(d['delta']).max(),
              tail_peak_mHz=abs(d['delta'][post]).max(),max_abs_P20_change_MW=abs(d['P20']*100-c['mw'][1]).max()))
        if kind in ('pulse','burst'):
            stop=2.2 if kind=='pulse' else 2+c['duration']
            for rank in (14,18,22,26,30,34):
                for delay in (.06,.2,.4):
                    y=d['relative'][(t>=round(stop+delay,3))&(t<stop+8.8)]
                    fits.append(dict(**key,kind=kind,rank=rank,delay=delay,**match(modes(y,rank=rank),ref)))
            if kind=='burst':
                for delay in (.5,1,1.5,2.):
                    mask=(t>=stop+delay)&(t<stop+7.)
                    single.append(dict(**key,delay=delay,**ringdown(t[mask]-stop-delay,d['delta'][mask])))
        elif kind=='tone':
            f=c['freq']
            stop=2+c['duration']
            mask=(t>=stop-10)&(t<stop)
            cols=np.column_stack([100*d['P20'],d['delta'],d['L16_17'],d['L16_19']])
            p,y,l,r=projection(t[mask]-2,cols[mask],f)
            tones.append(dict(**key,hz=f,cmd_MW=c['amp'],terminal_MW=abs(p),
                  speed_mHz=abs(y),line16_17_MW=abs(l),line16_19_MW=abs(r),
                  gain_mHz_MW=abs(y/p),phase_deg=np.angle(y/p,deg=True),
                  input_phase_deg=np.angle(p/(-1j*c['amp']),deg=True)))
        elif kind=='sag':
            on=d.get('ON_20',np.ones_like(t))
            def first(condition):
                return t[condition][0] if condition.any() else np.nan
            faults.append(dict(**key,shunt_Mvar=c['amp'],duration_ms=c['duration']*1000,min_V20=d['V20'].min(),
                  min_P20_MW=100*d['P20'].min(),P20_at3_MW=100*d['P20'][np.searchsorted(t,3)],
                  min_on=on.min() if profile!='pq' else np.nan,
                  filtered_below_s=first(d['VF_20']<.70) if profile!='pq' else np.nan,
                  off_s=first(on<.01),ramp_start_s=first((t>2.1)&(on>0)) if on.min()<.01 else np.nan,
                  full_s=first((t>2.1)&(on>=1)) if on.min()<.01 else np.nan,
                  P20_end_MW=100*d['P20'][-1],min_V4=d['V4'].min(),min_V21=d['V21'].min(),
                  peak_speed_mHz=abs(d['delta']).max()))
        elif kind=='ai':
            mask=(t>=2)&(t<2+c['duration'])
            x=np.stack([100*d[f'P{b}'][mask] for b in BUSES],axis=1)
            workloads.append(dict(**key,aggregate_mean_MW=x.sum(axis=1).mean(),
                       aggregate_sd_MW=x.sum(axis=1).std(),V20_min=d['V20'][mask].min(),
                       L16_17_sd_MW=d['L16_17'][mask].std(),speed_sd_mHz=d['delta'][mask].std(),
                       peak_speed_mHz=abs(d['delta'][mask]).max()))
    a=write('fits',fits)
    write('modes',a.groupby(['case','kind','profile','dt_ms'],sort=False).agg(
        freq_Hz=('hz','median'),damping_pct=('damping_pct','median'),low_pct=('damping_pct','min'),
        high_pct=('damping_pct','max'),min_MAC=('mac','min')).reset_index())
    for label,rows in [('quality',quality),('tones',tones),('sags',faults),
                       ('workloads',workloads),('single_channel',single)]:
        if rows:
            write(label,rows)


if __name__=='__main__':
    if '--pack' in sys.argv:
        pack()
    extract()
