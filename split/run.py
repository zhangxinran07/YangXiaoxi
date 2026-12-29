"""Batch entry point. Invoke via resonance/queue_run.py in the repository root."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from model import ROOT, RAW, BUSES, DLL, parts, records, settings, template

sys.path.insert(0, str(ROOT/'resonance'))
from simulate import p, call, setup, _f, _i, dyntools


class Sites:
    def __init__(self, strategy):
        self.strategy = strategy
        self.loads = parts(strategy)

    def add_probes(self):
        # Add the cooling ID before CONL. Both station IDs are zero until after CONL.
        for b in BUSES:
            if p.loddt2(b,'4','MVA','ACT')[0] == 0:
                raise ValueError('ID 4 already exists')
            if len(self.loads) == 2:
                call(p.load_data_6, b, '4', [1,_i,_i,_i,1,_i,_i], [0.]*8)

    def set_power(self, b, mw):
        for lid, fraction in self.loads:
            call(p.load_chng_6, b, lid, [], [float(mw*fraction),0.,0.,0.,0.,0.,_f,_f])

    def attach(self, meta):
        Path('sites.dyr').write_text(records(self.strategy), encoding='ascii')
        call(p.dyre_add, [_i]*4, 'sites.dyr','','')
        indices = {}
        for b in BUSES:
            bg = call(p.lmodind,b,'1','CHARAC','CON')
            call(p.load_array_channel,[-1,1,b],'1',f'BG{b}')
            for lid, _ in self.loads:
                key = f'{b}_{lid}'
                if lid == '4':
                    call(p.load_array_channel,[-1,1,b],lid,f'C{b}')
                    call(p.load_array_channel,[-1,2,b],lid,f'QC{b}')
                loc = {k:call(p.lmodind,b,lid,'CHARAC',k) for k in ('CON','STATE','VAR')}
                indices[key] = loc
                assert bg != loc['CON']
                v = settings(self.strategy,b,lid)
                for off in (0,1,2,3,4,11,17,18,164,165,168,170,172):
                    value = call(p.dsrval,'CON',loc['CON']+off)
                    assert np.isclose(value,v[off]),(b,lid,off,value,v[off])
                for off, label in [(3,'ON'),(98,'IR')]:
                    call(p.var_channel,[-1,loc['VAR']+off],f'{label}{key}')
                call(p.state_channel,[-1,loc['STATE']+7],f'VF{key}')
        meta['indices'] = indices


def run(tag, faults, strategy='split', duration=.08, dt=.002, end=32):
    print(time.ctime(),'BEGIN',tag,flush=True)
    assert tag.isascii() and tag.replace('_','').isalnum()
    dest = RAW/tag
    dest.mkdir(exist_ok=True,parents=True)
    os.chdir(dest)
    for path in ('trace.npz','data.out'):
        Path(path).unlink(missing_ok=True)
    for name,src in [('base.sav','ieee39_RE.sav'),('base.dyr','IEEE39_RE.dyr'),
                     ('loads.dyr','ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr')]:
        shutil.copyfile(ROOT/'Cases'/'IEEE39'/src,name)
    meta = setup(1.,dt,filter_time=.008,station=Sites(strategy))
    meta.update(tag=tag,strategy=strategy,faults=faults,duration=duration,end=end)
    Path('meta.json').write_text(json.dumps(meta,indent=1))
    call(p.run,0,2.,0,1,0)
    if faults:
        for b,mvar in faults:
            call(p.dist_bus_fault,b,1,0.,[0.,-float(mvar)])
        call(p.run,0,2.+duration,0,1,0)
        for i in reversed(range(1,len(faults)+1)):
            call(p.dist_clear_fault,i)
    call(p.run,0,float(end),0,1,0)
    f = dyntools.CHNF(str(dest/'data.out'))
    _,labels,data = f.get_data()
    raw = {('t' if i=='time' else label):np.array(data[i]) for i,label in labels.items()}
    np.savez('trace.npz',**raw)
    print(time.ctime(),'DONE',tag,'V/ON_U/ON_C',
          [(round(raw[f'V{b}'].min(),3), raw[f'ON{b}_2'].min(),
            raw.get(f'ON{b}_4',np.ones(1)).min()) for b in BUSES],flush=True)
    os.chdir(ROOT)


if __name__ == '__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    template()
    call(p.psseinit,20000)
    try:
        os.chdir(DLL.parent)
        call(p.addmodellibrary,DLL.name)
        os.chdir(ROOT)
        for job in jobs:
            run(**job)
    finally:
        p.pssehalt_2()
