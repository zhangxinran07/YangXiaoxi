"""PSS/E 35.5. Invoke with resonance/queue_run.py."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np

from station import ROOT, BUSES, DLL, records, params, template
sys.path.insert(0,str(ROOT/'resonance'))
from simulate import p, call, dyntools, _f, _i, setup, MEAN, set_p
from load_signals import generate_ai_datacenter_signal
OUT=ROOT/'local'/'perc1'


class Stations:
    def __init__(self,profile):
        self.profile=profile
        self.indices={}

    def add_probes(self):
        for bus in BUSES:
            if p.loddt2(bus,'3','MVA','ACT')[0]==0:
                raise ValueError('ID 3 in use')
            call(p.load_data_6,bus,'3',[1,_i,_i,_i,1,_i,_i],[0.]*8)

    def attach(self,meta):
        if self.profile!='pq':
            Path('stations.dyr').write_text(records(self.profile),encoding='ascii')
            call(p.dyre_add,[_i]*4,'stations.dyr','','')
        for bus in BUSES:
            call(p.load_array_channel,[-1,1,bus],'3',f'EXT{bus}')
            call(p.load_array_channel,[-1,1,bus],'1',f'BG{bus}')
            bg=call(p.lmodind,bus,'1','CHARAC','CON')
            if self.profile=='pq':
                continue
            indices={k:call(p.lmodind,bus,'2','CHARAC',k) for k in ('VAR','STATE','CON')}
            self.indices[bus]=indices
            print('STATION',bus,'BG',bg,indices,flush=True)
            assert bg!=indices['CON']
            for offset in (0,5,11,17,18,168,170,172):
                val=call(p.dsrval,'CON',indices['CON']+offset)
                assert np.isclose(val,params(self.profile)[offset]),(bus,offset,val)
            for offset,name in [(0,'V0'),(1,'P0'),(2,'Q0'),(3,'ON'),(98,'IR'),(99,'II')]:
                call(p.var_channel,[-1,indices['VAR']+offset],f'{name}_{bus}')
            for offset,name in [(0,'IP'),(4,'IQ'),(7,'VF')]:
                call(p.state_channel,[-1,indices['STATE']+offset],f'{name}_{bus}')
        meta['indices']=self.indices


def probe(bus,x):
    call(p.load_chng_6,bus,'3',[],[float(x),0.,0.,0.,0.,0.,_f,_f])


def run(tag,profile,kind='pulse',dt=.002,bus=20,amp=10.,freq=1.02,duration=16.):
    print(time.ctime(),'BEGIN',tag,flush=True)
    if not tag.isascii() or not tag.replace('_','').isalnum():
        raise ValueError(tag)
    dest=OUT/tag
    dest.mkdir(parents=True,exist_ok=True)
    os.chdir(dest)
    Path('trace.npz').unlink(missing_ok=True)
    src=ROOT/'Cases'/'IEEE39'
    for name,fn in [('base.sav','ieee39_RE.sav'),('base.dyr','IEEE39_RE.dyr'),
                    ('loads.dyr','ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr')]:
        shutil.copyfile(src/fn,name)
    st=Stations(profile)
    meta=setup(1.,dt,filter_time=.008,station=st)
    meta.update(profile=profile,kind=kind,tag=tag,bus_in=bus,amp=amp,freq=freq,duration=duration)
    Path('meta.json').write_text(json.dumps(meta,indent=1))
    def advance(t):
        call(p.run,0,float(t),0,1,0)
    advance(2.)
    def command(b,delta):
        # Research extension: replace the initial power reference on the fixed MVA base.
        mw=MEAN[BUSES.index(b)]
        if profile=='pq':
            set_p(b,mw+delta)
        else:
            call(p.change_var,st.indices[b]['VAR']+1,float(.5*(1+delta/mw)))
    if kind=='pulse':
        probe(bus,amp)
        advance(2.2)
        probe(bus,0.)
        advance(16.2)
    elif kind=='quiet':
        advance(16.2)
    elif kind=='tone':
        for k in range(round(duration/.02)):
            command(bus,amp*np.sin(2*np.pi*freq*k*.02))
            advance(2+(k+1)*.02)
        command(bus,0.)
        advance(2+duration+14)
    elif kind=='burst':
        for k in range(round(duration/.02)):
            probe(bus,amp*(1-np.cos(2*np.pi*freq*k*.02)))
            advance(2+(k+1)*.02)
        probe(bus,0.)
        advance(2+duration+14)
    elif kind=='ai':
        n=round(duration/.01)
        x=generate_ai_datacenter_signal(5000+n,.01,seed=42)[5000:]
        taper=np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])*.01,0,1)
        x=(x-np.average(x,weights=taper,axis=0))*taper[:,None]
        for k,row in enumerate(x):
            for b,delta in zip(BUSES,row):
                command(b,delta)
            advance(2+(k+1)*.01)
        advance(2+duration+14)
    elif kind=='sag':
        call(p.dist_bus_fault,bus,1,0.,[0.,-float(amp)])
        advance(2.+duration)
        call(p.dist_clear_fault,1)
        advance(22.)
    elif kind=='var_test':
        idx=st.indices[bus]['VAR']+1
        v=call(p.dsrval,'VAR',idx)
        print('INITIAL VAR',v,flush=True)
        call(p.change_var,idx,v*1.02)
        advance(2.6)
        call(p.change_var,idx,v)
        advance(5.)
    else:
        raise ValueError(kind)
    f=dyntools.CHNF(str(dest/'data.out'))
    _,labels,data=f.get_data()
    np.savez_compressed('trace.npz',**{('t' if i=='time' else label):np.array(data[i])
                                       for i,label in labels.items()})
    print(time.ctime(),'DONE',tag,len(data['time']),flush=True)
    os.chdir(ROOT)


if __name__=='__main__':
    jobs=json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    template()
    call(p.psseinit,20000)
    try:
        os.chdir(DLL.parent)
        call(p.addmodellibrary,DLL.name)
        os.chdir(ROOT)
        for task in jobs:
            run(**task)
    finally:
        p.pssehalt_2()
