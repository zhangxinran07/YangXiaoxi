"""Isolated IEEE39_RE experiments. Run with queue_run.py, never on live case files."""
from pathlib import Path
import json
import os
import shutil
import sys
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from psse_dynamic import psspy as p, dyntools, _i, _f

OUT = ROOT / 'local' / 'experiments'
BUSES = (4, 20, 21)
MEAN = np.array([212., 245.1, 276.41])
LINES = [(16,17), (16,19), (17,18), (2,3), (3,4), (4,14), (21,22)]


def call(fn, *args, **kwargs):
    r = fn(*args, **kwargs)
    code = r[0] if isinstance(r, tuple) else r
    if code:
        raise RuntimeError(f'{fn.__name__} {args}: {code}')
    if isinstance(r, tuple):
        return r[1]


def set_p(bus, mw):
    call(p.load_chng_6, bus, '2', [], [float(mw), 0., 0., 0., 0., 0., _f, _f])


def setup(scale, dt, scheme='margin', filter_time=None, station=None):
    call(p.case, 'base.sav')
    requested = getattr(station,'base_hz',None)
    if requested is not None:
        call(p.base_frequency,float(requested))
        assert call(p.base_frequency)==requested
    mw = MEAN * scale
    terminals = getattr(station, 'terminals', {})
    for source, terminal in terminals.items():
        call(p.splt,source,terminal,f'DC{source}',_f)
    for source in BUSES:
        bus = terminals.get(source,source)
        if p.loddt2(bus, '2', 'MVA', 'ACT')[0] == 0:
            raise ValueError('ID 2 in use')
        call(p.load_data_6, bus, '2', [1,_i,_i,_i,1,_i,_i], [0.]*8)
    if station is not None:
        station.add_probes()
    gb = call(p.amachint, -1, 4, ['NUMBER'])[0]
    gen, limit, mbase = np.asarray(call(p.amachreal, -1, 4, ['PGEN','PMAX','MBASE']))
    headroom = np.maximum(0, np.minimum(limit, .9*mbase)-gen)
    headroom[np.array(gb) >= 40] = 0
    weights = headroom if scheme == 'margin' else np.sqrt(headroom)
    for b, pg, add in zip(gb, gen, mw.sum()*weights/weights.sum()):
        if b != 39 and add > 0:
            call(p.machine_chng_2, b, '1', realar1=float(pg+add))
    call(p.solution_parameters_3, [_i,100,_i], [_f]*19)
    call(p.conl, _i,_i,1,[0,_i],[_f]*4)
    call(p.bsys, sid=1, numbus=11, buses=[3,4,15,20,21,24,25,27,28,12,39])
    for all_buses in (0,1):
        call(p.conl, 1,all_buses,2,[_i,_i],[50.,50.,0.,50.])
    call(p.conl, _i,_i,3,[_i,_i],[_f]*4)
    # Install pure active power after conversion, before the load flow.
    install = getattr(station, 'set_power', set_p)
    for b, val in zip(BUSES, mw):
        install(terminals.get(b,b), val)
    call(p.fdns, [1,0,1,1,1,0,99,0])
    call(p.solved)
    fields = ['PGEN','QGEN','PMAX','QMAX','QMIN','MBASE']
    meta = dict(bus=gb, scale=scale, scheme=scheme, dt=dt, mw=mw.tolist(),
                **dict(zip(fields, call(p.amachreal,-1,4,fields))))
    print('DISPATCH', meta, flush=True)
    call(p.cong, 0)
    call(p.ordr, 0)
    call(p.fact)
    for _ in range(2):
        call(p.tysl, 0)
    call(p.dyre_new, [1,1,1,1], 'base.dyr', '', '', '')
    call(p.dyre_add, [_i]*4, 'loads.dyr', '', '')
    for j,val in zip([40,41,42,44,46],[0.,1.8,.22,.08,.2]):
        call(p.change_ldmod_con, 3,'1','CMLDBLU2',j,val)
    call(p.dynamics_solution_param_2, [99]+[_i]*7,[1.,_f,dt,filter_time or 4*dt]+[_f]*4)
    call(p.delete_all_plot_channels)
    for b in range(30,40):
        call(p.machine_array_channel, [-1,7,b], '1', f'SPD{b}')
        call(p.machine_array_channel, [-1,1,b], '1', f'ANG{b}')
    for source in BUSES:
        b = terminals.get(source,source)
        call(p.load_array_channel, [-1,1,b], '2', f'P{b}')
        call(p.load_array_channel, [-1,2,b], '2', f'Q{b}')
        call(p.voltage_channel, [-1,-1,-1,b], f'V{b}')
    for a,b in LINES:
        call(p.branch_p_channel, [-1,-1,-1,a,b], '1', f'L{a}_{b}')
    if station is not None:
        station.attach(meta)
    call(p.strt_2, [0,1], str(Path.cwd()/'data.out'))
    if requested is not None:
        meta['base_hz'] = call(p.base_frequency)
        assert meta['base_hz']==requested
    return meta


def experiment(tag, scale=1., dt=.002, scheme='margin', kind='pulse', bus=20,
               amp=10., freq=1., phase=(0.,0.,0.), period=.02, duration=20., perturb=.01):
    if not tag.isascii() or not tag.replace('_','').isalnum():
        raise ValueError("Invalid case name")
    dest = OUT/tag
    dest.mkdir(exist_ok=True, parents=True)
    print(time.ctime(), 'BEGIN', tag, flush=True)
    for f in ('trace.npz','case.lsa','mat.txt','eig.txt'):
        (dest/f).unlink(missing_ok=True)
    os.chdir(dest)
    src = ROOT / 'Cases' / 'IEEE39'
    for name, fn in [('base.sav','ieee39_RE.sav'),('base.dyr','IEEE39_RE.dyr'),
                     ('loads.dyr','ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr')]:
        shutil.copyfile(src/fn, name)
    try:
        filter_time=.008 if kind=='burst' else 4*dt
        meta = setup(scale,dt,scheme,filter_time)
        meta.update(filter_time=filter_time,perturb=perturb)
        meta.update(tag=tag, kind=kind, bus_in=bus, amp=amp, freq=freq,
                    phase=phase, period=period, duration=duration)
        Path('meta.json').write_text(json.dumps(meta, indent=1))
        base = scale * MEAN
        idx = [BUSES.index(bus)] if bus else list(range(3))

        def advance(t):
            call(p.run, 0,float(t),0,1,0)

        if kind == 'astr':
            err = p.astr(0,.01,perturb,0,[],[],1,[1],[36],
                         1,[4],[.01],[39],['1'],['VREF39'],'case.lsa')
            print(tag,'ASTR',err,flush=True)
            if err:
                raise RuntimeError('ASTR failed')
            return
        advance(2.)
        if kind == 'pulse':
            for i in idx:
                set_p(BUSES[i],base[i]+amp)
            advance(2.2)
        elif kind in ('tone','burst'):
            for k in range(round(duration/period)):
                for i in idx:
                    angle=2*np.pi*freq*k*period+phase[i]
                    signal=(1-np.cos(angle)) if kind=='burst' else np.sin(angle)
                    set_p(BUSES[i],base[i]+amp*signal)
                advance(2.+(k+1)*period)
        elif kind == 'ai':
            # Replay the same seed and phase schedule, with short ramps at the ends.
            from load_signals import generate_ai_datacenter_signal
            n = round(duration/.01)
            x = generate_ai_datacenter_signal(5000+n,.01,seed=42)[5000:]
            taper = np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])*.01,0.,1.)
            x = (x - np.average(x,axis=0,weights=taper))*taper[:,None]
            for k, row in enumerate(x):
                for i in range(3):
                    set_p(BUSES[i],base[i]+row[i])
                advance(2.+(k+1)*.01)
        elif kind != 'quiet':
            raise ValueError(kind)
        for i in idx:
            set_p(BUSES[i],base[i])
        advance(2.+(duration if kind in ('ai','tone','burst') else .2)+14.)
        f=dyntools.CHNF(str(dest/'data.out'))
        _, labels, data = f.get_data()
        np.savez_compressed('trace.npz', **{('t' if i=='time' else label):np.array(data[i])
                                          for i,label in labels.items()})
        print(time.ctime(), 'DONE', tag, len(data['time']),flush=True)
    finally:
        os.chdir(ROOT)


if __name__ == '__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    call(p.psseinit, 20000)
    try:
        for cfg in jobs:
            experiment(**cfg)
    finally:
        p.pssehalt_2()
    for cfg in jobs:
        if cfg.get('kind') == 'astr' and (OUT/cfg['tag']/'case.lsa').exists():
            subprocess.run([sys.executable, str(ROOT/'resonance'/'check_linear.py'), cfg['tag']], check=True)
