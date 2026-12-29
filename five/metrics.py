"""Offline metrics for native PSS/E channels. --pack needs local runs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

from design import BASE_HZ, BUSES, RAW, OUT, layout
from results import sustained

HERE = Path(__file__).resolve().parent
DATA = OUT/'traces.npz'


def jobs(*groups):
    return [j for group in groups for j in
            json.loads((HERE/f'{group}.json').read_text('utf-8-sig'))]


def load(j):
    d = RAW/j['tag']
    c = json.loads((d/'meta.json').read_text())
    assert c['base_hz']==BASE_HZ
    for k,v in j.items():
        if k!='angles':
            assert c.get('fault_bus' if k=='bus' else k,False)==v,(k,v)
    with np.load(d/'trace.npz') as a:
        z = dict(a)
    assert j.get('angles',False)==('TH21' in z)
    t=z['t']
    assert abs(t[-1]-c['end'])<.02 and np.all(np.diff(t)>=0)
    assert np.diff(t).max()<1.05*c['dt']
    assert all(np.all(np.isfinite(y)) for y in z.values())
    assert c['bus'][:10]==list(range(30,40))
    return c,z


def pack():
    OUT.mkdir(exist_ok=True,parents=True)
    entries={}
    for j in jobs('compare','verify','long'):
        c,z = load(j)
        tag = j['tag']
        t = z['t']
        kind = c['kind']
        x = dict(t=t,df=BASE_HZ*np.average([z[f'SPD{g}'] for g in range(30,40)],
                                      weights=c['MBASE'][:10],axis=0))
        x['rel_turns'] = np.unwrap(np.deg2rad(z['ANG33']-z['ANG39']))/(2*np.pi)
        x['rel_speed'] = z['SPD33']-z['SPD39']
        if 'TH21' in z:
            x['angle21']=z['TH21']
        for b,mw in zip(BUSES,c['mw']):
            for lid,f in layout(kind).items():
                suffix = str(b) if lid=='2' else f'{b}_{lid}'
                assert abs(z['P'+suffix][0]*100-mw*f)<.002,(tag,suffix)
                assert abs(z['Q'+suffix][0]*100)<.002
            for prefix in ('P','Q'):
                x[f'{prefix}conv{b}']=sum(z[f'{prefix}{b}_{i}']*100 for i in layout(kind)
                                            if i not in ('2','4'))
            x[f'V{b}']=z[f'V{b}']
            x[f'FMEAS{b}']=z[f'FMEAS{b}']
            x[f'UPS{b}']=100*z[f'P{b}']
            x[f'VFD{b}']=100*z[f'P{b}_4']
            for lid in ('2','4'):
                x[f'ON{b}_{lid}']=z[f'ON{b}_{lid}']
            x[f'ZIP{b}']=100*z[f'STAT{b}' if kind=='wecc' else f'P{b}_7']
            for num,ty in enumerate('AB' if kind=='five' else 'ABC',5):
                key=f'{ty}{b}'
                x['W'+key]=1+z['W'+key]
                x['MP'+key]=100*z['MP'+key if kind=='wecc' else f'P{b}_{8 if num==7 else num}']
                x['MQ'+key]=100*z['MQ'+key]
                x['RAT'+key]=z['RAT'+key]
                x['TE'+key]=z['TE'+key]
                x['TL'+key]=z['TL'+key]
                if kind=='wecc':
                    x['FR'+key]=z['FR'+key]
                    x[f'BASE{b}']=z[f'BASE{b}']
        # Preserve native time around switches, motor recovery and the first swing.
        keep=(t>=1.90)&(t<=4.2)
        keep[::round(.02/c['dt'])]=True
        keep[-1]=True
        for name,y in x.items():
            if name.startswith(('ON','FR')):
                ii=np.flatnonzero(np.diff(y>0))
                keep[ii]=keep[ii+1]=True
            if name.startswith(('df','V','W')):
                for lo,hi in ((1.95,5.99),(7,33)):
                    ii=np.flatnonzero((t>=lo)&(t<hi))
                    if len(ii):
                        keep[ii[y[ii].argmin()]]=keep[ii[y[ii].argmax()]]=True
        c['fields']=list(x)
        c['no_uv']=c.get('no_uv',False)
        entries[tag+'_meta']=json.dumps(c)
        entries[tag]=np.stack([v[keep] for v in x.values()]).astype('f4')
    np.savez_compressed(DATA,**entries)
    limits=[]
    for j in jobs('limits'):
        assert json.loads((RAW/j['tag']/'meta.json').read_text())['base_hz']==BASE_HZ
        with np.load(RAW/j['tag']/'trace.npz') as z:
            t = z['t']
            bad = np.flatnonzero(~np.isfinite(np.stack(list(z.values()))).all(axis=0))
            limits.append(dict(case=j['tag'],base_Hz=BASE_HZ,dt_ms=j['dt']*1000,finite=not len(bad),
                               first_bad_s=t[bad[0]] if len(bad) else np.nan))
    pd.DataFrame(limits).to_csv(OUT/'limits.csv',index=False,float_format='%.8g')
    times=[]
    for i,j in enumerate(jobs('speed')):
        c,z=load(j)
        assert c['lean'] and len(z)==37
        times.append(dict(order=i+1,base_Hz=BASE_HZ,round=i//3,case=c['tag'],dt_ms=1000*c['dt'],
                          channels=len(z)-1,samples=len(z['t']),V21_min=z['V21'].min(),
                          **{k:c[k] for k in ('setup_s','run_s','cpu_s')}))
    pd.DataFrame(times).to_csv(OUT/'timing.csv',index=False,float_format='%.10g')


def read(tag):
    with np.load(DATA,allow_pickle=False) as a:
        c=json.loads(str(a[tag+'_meta']))
        assert c['base_hz']==BASE_HZ
        return dict(zip(c['fields'],a[tag].astype(float))),c


def summary(tag):
    x,c=read(tag)
    kind=c['kind']
    t=x['t']
    start,clear=t[1:][np.diff(t)==0] if c['amp'] else (2.,2.)
    shock=(t>=start)&(t<5.99)
    late=t>7
    v=np.min([x[f'V{b}'] for b in BUSES],axis=0)
    f=c['base_hz']+x['df']
    q=sum(x[f'Qconv{b}'] for b in BUSES)
    span=np.linspace(clear+.005,clear+.105,501)
    motor=[]
    for b in BUSES:
        for ty in ('AB' if kind=='five' else 'ABC'):
            key=f'{ty}{b}'
            w=x['W'+key]
            rat=x['RAT'+key][0]
            frac=x.get('FR'+key,np.ones_like(t))
            i=np.flatnonzero(shock)[np.argmin(w[shock])]
            back=sustained(t,w>=.95*w[0],max(clear,t[i])) if w[i]<.95*w[0] else np.nan
            motor.append(dict(case=tag,bus=b,motor='BC' if kind=='five' and ty=='B' else ty,
                              P0_MW=x['MP'+key][0],gross_Q0_Mvar=x['MQ'+key][0],
                              base_MVA=rat,LF=x['MP'+key][0]/rat,
                              w0=w[0],wmin=w[i],return95_ms=(back-clear)*1000,
                              below001_ms=1000*np.sum(np.diff(t)[(w[:-1]<.01)&shock[:-1]]),
                              min_online=frac.min()))
    # Independent consistency check: d(relative angle in turns) = f_base * speed difference * dt.
    dt=np.diff(t)
    ii=(t[1:]>2.01)&(t[1:]<4.15)&(dt>0)
    speed=x['rel_speed']
    reg=(dt*(speed[1:]+speed[:-1])/2)[ii]
    hz=(reg@np.diff(x['rel_turns'])[ii])/(reg@reg) if c['amp'] else np.nan
    u=x['V21']/x['V21'][0]
    zip_err=x['ZIP21']-x['ZIP21'][0]*(.179611650485437*u*u+.820388349514563*u)
    grid=dict(case=tag,base_Hz=c['base_hz'],swing_Hz=hz,ZIP21_error_MW=abs(zip_err[shock]).max(),dt_ms=c['dt']*1000,ms=c['ms'] if c['amp'] else 0,
              vmin=v[shock].min(),V90_ms=(sustained(t,v>=.9,clear)-clear)*1000 if c['amp'] else np.nan,
              V100=np.interp(clear+.1,t,v),fmax=f[shock].max(),fmin=f[shock].min(),
              Q_5_105_Mvar=np.trapz(np.interp(span,t,q),span)/.1,
              A21_min=x['WA21'][shock].min(),A21_online=x.get('FRA21',np.ones_like(t)).min(),
              UPS_off_MW=sum(.6*mw for b,mw in zip(BUSES,c['mw']) if x[f'ON{b}_2'][shock].min()<=0),
              VFD_off_MW=sum(.2*mw for b,mw in zip(BUSES,c['mw']) if x[f'ON{b}_4'][shock].min()<=0),
              UPS_end_MW=sum(x[f'UPS{b}'][-1] for b in BUSES),
              late_fmin=f[late].min() if c['end']==32 else np.nan)
    return grid,motor


def timing():
    t=pd.read_csv(OUT/'timing.csv')
    t=t[t['round']>0].copy()
    t['variant']=t['case'].str.split('_').str[-1]
    wall=t.pivot(index='round',columns='variant',values='run_s')
    print('Median run time in seconds',wall.median().to_dict())
    for k in ('wecc','old'):
        print('Paired change vs',k,100*(wall.five/wall[k]-1).median(),'%')


if __name__=='__main__':
    if '--pack' in sys.argv:
        pack()
    grid,rows=[],[]
    for j in jobs('compare','verify','long'):
        g,m=summary(j['tag'])
        grid.append(g)
        rows.extend(m)
    for name,data in [('grid',grid),('motors',rows)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False,float_format='%.9g')
    timing()
