"""Build public summary tables from private dynamic run files."""
import json
import numpy as np
import pandas as pd
from identify import RAW, HOME, fit, mac, trace, modes
from transfer import channels, response, tone

HERE = HOME/'resonance'
TABLE = HOME/'reference'/'resonance'
PAIR = (38,34)
TABLE.mkdir(exist_ok=True,parents=True)


def save(key,rows):
    df = pd.DataFrame(rows)
    df.to_csv(TABLE/f'{key}.csv',index=False,float_format='%.8g',lineterminator='\n')
    return df


def jobs():
    return [item for src in ['probe','sweep','confirm']
            for item in json.loads((HERE/f'{src}.json').read_text('utf-8-sig'))]


def match(candidates, ref):
    pool = [m for m in candidates if abs(m['hz']-ref['hz']) < .10]
    best = max(pool, key=lambda m: mac(m['shape'],ref['shape']))
    v = best['shape']
    return dict(hz=best['hz'],damping_pct=best['damping'],decay_per_s=best['decay'],
                mac=mac(v,ref['shape']),phase_deg=np.angle(v[8]/v[4],deg=True))


def study():
    ref = min(fit('b20'),key=lambda m:abs(m['hz']-1.02))
    v = ref['shape']/ref['shape'][8]
    save('mode_shape',[dict(bus=30+i, magnitude=abs(a),phase_deg=np.angle(a,deg=True))
                       for i,a in enumerate(v)])
    cases,subset,tones,decay,bursts = [],[],[],[],[]
    for job in jobs():
        tag = job['tag']
        if job.get('kind')=='astr':
            continue
        t,d,c = trace(tag)
        out = channels(d,PAIR)
        spd = out[:,0]
        cases.append(dict(case=tag,kind=c['kind'],scale=c['scale'],dt=c['dt'],
                          end_s=t[-1],pre_peak_mHz=abs(spd[t<1.95]).max(),
                          peak_mHz=abs(spd).max(),tail_peak_mHz=abs(spd[-100:]).max(),
                          min_site_voltage_pu=min(d['V'+str(b)].min() for b in (4,20,21)),
                          peak_abs_site_Q_Mvar=max(abs(d['Q'+str(b)]).max()*100 for b in (4,20,21)),
                          p39_MW=c['PGEN'][9],pmax_excess_MW=max(np.subtract(c['PGEN'],c['PMAX'])),
                          qmax_excess_Mvar=max(np.subtract(c['QGEN'],c['QMAX'])),
                          qmin_excess_Mvar=max(np.subtract(c['QMIN'],c['QGEN']))))
        if c['kind'] in ('tone','ai','burst'):
            for k in (-2,0,2,4,6,8,10,12):
                stop=2.+c['duration']
                section = spd[(t>=stop+k)&(t<stop+k+2)]
                decay.append(dict(case=tag,relative_start_s=k,rms_mHz=np.sqrt(np.mean(section**2))))
        if c['kind']=='burst':
            stop=2.+c['duration']
            for rank in (14,18,22,26,30,34):
                for delay in (.06,.2,.4):
                    vec=d['relative'][(t>=stop+delay)&(t<stop+8.8)]
                    row=match(modes(vec,rank=rank),ref)
                    bursts.append(dict(case=tag,step_ms=c['dt']*1000,scale=c['scale'],
                                       delay=delay,rank=rank,**row))
        if c['kind']=='pulse':
            for order in (14,18,22,26,30,34):
                for start in (2.26,2.4,2.6):
                    found=modes(d['relative'][(t>=start)&(t<11)],rank=order)
                    subset.append(dict(case=tag,rank=order,start_s=start,**match(found,ref)))
        if c['kind']=='tone':
            x,y = tone(tag,PAIR)
            amp = np.abs(x).sum()
            ref_idx = int(np.argmax(np.abs(x))) if c['bus_in'] else 0
            ph = np.angle(y[0]/x[ref_idx],deg=True)
            _,y2=tone(tag,PAIR,8)
            off = t>=2.+c['duration']+.05
            post = modes(d['relative'][off][:875])
            m = match(post,ref)
            tones.append(dict(case=tag,bus=c['bus_in'],hz=c['freq'],dt=c['dt'],
                              command_per_site_MW=c['amp'],measured_sum_MW=amp,
                              speed_mHz=abs(y[0]),gain_mHz_MW=abs(y[0])/amp,phase_deg=ph,
                              line16_17_MW=abs(y[1]),line16_19_MW=abs(y[2]),
                              last8_mHz=abs(y2[0]),post_hz=m['hz'],post_damping_pct=m['damping_pct'],
                              post_mac=m['mac']))
    save('checks',cases)
    burst=save('burst_fits',bursts)
    grouped=burst.groupby(['step_ms','scale']).agg(
        hz=('hz','median'),zeta_median_pct=('damping_pct','median'),
        low_pct=('damping_pct','min'),high_pct=('damping_pct','max'),min_mac=('mac','min'))
    save('burst',grouped.reset_index())
    save('ringdown',decay)
    save('tones',tones)
    frame=save('sensitivity',subset)
    keep=frame[(frame['rank']==18)&(frame['start_s']==2.26)].copy()
    stats=frame.groupby('case').agg(median_pct=('damping_pct','median'),low_pct=('damping_pct','min'),
                                   high_pct=('damping_pct','max'),min_mac=('mac','min'))
    save('poles',keep.merge(stats,on='case'))
    f=np.arange(.25,2.01,.01)
    gains=[]
    for bus in [4,20,21]:
        h=response(f'b{bus}',PAIR,f)
        for hz,s in zip(f,h):
            gains.append(dict(bus=bus,hz=hz,gain_mHz_MW=abs(s[0]),phase_deg=np.angle(s[0],deg=True),
                              line16_17_gain=abs(s[1]),line16_19_gain=abs(s[2])))
    save('response',gains)


if __name__ == '__main__':
    study()
