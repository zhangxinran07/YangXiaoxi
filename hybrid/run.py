"""Run only via resonance/queue_run.py. All files written to isolated case directories."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from site_models import ROOT, RAW, BUSES, DLL, records, shares, template, motor, electronic

sys.path.insert(0,str(ROOT/'resonance'))
from simulate import p, call, setup, _f, _i, dyntools


class Sites:
    def __init__(self,plan,policy,torque):
        self.plan,self.policy,self.torque = plan,policy,torque
        self.loads = shares(plan)

    def add_probes(self):
        for source in BUSES:
            b = getattr(self,'terminals',{}).get(source,source)
            for lid in self.loads:
                if lid == '2':
                    continue
                if p.loddt2(b,lid,'MVA','ACT')[0] == 0:
                    raise ValueError((b,lid,'occupied'))
                call(p.load_data_6,b,lid,[1,_i,_i,_i,1,_i,_i],[0.]*8)

    def set_power(self,b,mw):
        for lid,fraction in self.loads.items():
            call(p.load_chng_6,b,lid,[],[float(mw*fraction),0.,0.,0.,0.,0.,_f,_f])

    def dyr(self):
        return records(self.plan,self.policy,self.torque)

    def extra(self,b,lid,loc):
        return False

    def attach(self,meta):
        Path('sites.dyr').write_text(self.dyr(),encoding='ascii')
        call(p.dyre_add,[_i]*4,'sites.dyr','','')
        meta['indices'] = {}
        for b in BUSES:
            bg = call(p.lmodind,b,'1','CHARAC','CON')
            call(p.load_array_channel,[-1,1,b],'1',f'BG{b}')
            for lid in self.loads:
                key = f'{b}_{lid}'
                if lid != '2':
                    for num,letter in ((1,'P'),(2,'Q')):
                        call(p.load_array_channel,[-1,num,b],lid,letter+key)
                loc = {k:call(p.lmodind,b,lid,'CHARAC',k) for k in ('CON','STATE','VAR')}
                assert bg != loc['CON']
                meta['indices'][key] = loc
                if self.extra(b,lid,loc):
                    continue
                if lid == '5':
                    expected = motor(self.plan,self.torque)
                    offs = [18,19,20,21,22,45,46,65,66,85,86]
                    for k,typ in enumerate('ABC'):
                        call(p.state_channel,[-1,loc['STATE']+4+k*6],f'W{typ}{b}')
                        for off,name in [(31+2*k,'MP'),(32+2*k,'MQ'),(71+16*k,'TE'),
                                         (80+16*k,'TL'),(83+16*k,'FR')]:
                            call(p.var_channel,[-1,loc['VAR']+off],f'{name}{typ}{b}')
                else:
                    expected = electronic(self.policy,b,lid)
                    offs = [0,1,2,3,4,20,96,98,100,108,170]
                    call(p.var_channel,[-1,loc['VAR']+3],'ON'+key)
                    call(p.state_channel,[-1,loc['STATE']+7],'VF'+key)
                for off in offs:
                    val = call(p.dsrval,'CON',loc['CON']+off)
                    assert np.isclose(val,expected[off]),(key,off,val,expected[off])


def run(tag,plan,amp=30000,bus=16,ms=80,dt=.002,end=32,policy='split',torque='mixed',
        sites=None,output=RAW,measure=False):
    print(time.ctime(),'BEGIN',tag,flush=True)
    assert tag.isascii() and tag.replace('_','').isalnum()
    dest = output/tag
    dest.mkdir(exist_ok=True,parents=True)
    os.chdir(dest)
    for filename in ('trace.npz','data.out'):
        Path(filename).unlink(missing_ok=True)
    for name,src in [('base.sav','ieee39_RE.sav'),('base.dyr','IEEE39_RE.dyr'),
                     ('loads.dyr','ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr')]:
        shutil.copyfile(ROOT/'Cases'/'IEEE39'/src,name)
    start = time.perf_counter()
    meta = setup(1.,dt,filter_time=.008,station=sites or Sites(plan,policy,torque))
    meta.update(tag=tag,plan=plan,policy=policy,torque=torque,amp=amp,fault_bus=bus,ms=ms,end=end)
    if not measure:
        Path('meta.json').write_text(json.dumps(meta,indent=1))
    ready = time.perf_counter()
    cpu = time.process_time()
    call(p.run,0,2.,0,1,0)
    if amp:
        call(p.dist_bus_fault,bus,1,0.,[0.,-float(amp)])
        call(p.run,0,2.+ms/1000,0,1,0)
        call(p.dist_clear_fault,1)
    call(p.run,0,float(end),0,1,0)
    if measure:
        meta.update(setup_s=ready-start,run_s=time.perf_counter()-ready,cpu_s=time.process_time()-cpu)
        Path('meta.json').write_text(json.dumps(meta,indent=1))
    f = dyntools.CHNF(str(dest/'data.out'))
    _,labels,data = f.get_data()
    raw = {('t' if i=='time' else label):np.array(data[i]) for i,label in labels.items()}
    np.savez('trace.npz',**raw)
    meters = getattr(sites,'terminals',{})
    wa = raw.get(f"WA{meters.get(21,21)}",[0.])
    print(time.ctime(),'DONE',tag,'Vmin',min(raw[f'V{meters.get(b,b)}'].min() for b in BUSES),
          'WA',min(wa),wa[-1],flush=True)
    os.chdir(ROOT)


if __name__=='__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    template()
    call(p.psseinit,20000)
    try:
        os.chdir(DLL.parent)
        call(p.addmodellibrary,DLL.name)
        os.chdir(ROOT)
        for j in jobs:
            run(**j)
    finally:
        p.pssehalt_2()
