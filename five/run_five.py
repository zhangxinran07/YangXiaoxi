"""Use the shared queue in resonance/queue_run.py."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from design import BASE_HZ, ROOT, RAW, BUSES, IDS, layout, records, meter_buses
from run_cases import DriveSites, sim

call,p = sim.call,sim.p


class Five(DriveSites):
    base_hz=BASE_HZ

    def __init__(self,kind,changes,lean,no_uv=False,angles=False):
        super().__init__(changes)
        self.kind,self.changes,self.lean = kind,changes,lean
        self.loads = layout(kind)
        self.terminals = meter_buses(kind)
        self.no_uv,self.angles = no_uv,angles
        assert not no_uv or kind=="wecc"

    def dyr(self):
        return records(self.kind,self.changes)

    def attach(self,meta):
        Path('sites.dyr').write_text(self.dyr(),encoding='ascii')
        call(p.dyre_add,[sim._i]*4,'sites.dyr','','')
        meta.update(kind=self.kind,changes=self.changes,lean=self.lean,indices={})
        meta['terminals']=self.terminals
        if self.angles and not self.terminals:
            call(p.voltage_and_angle_channel,[-1,-1,-1,21],['VM21','TH21'])
        meta['no_uv']=self.no_uv
        for source in BUSES:
            b = self.terminals.get(source,source)
            bg = call(p.lmodind,source,'1','CHARAC','CON')
            if self.terminals:
                assert p.loddt2(b,'1','MVA','ACT')[0]!=0
                call(p.voltage_and_angle_channel,[-1,-1,-1,b],[f'VM{b}',f'TH{b}'])
                call(p.voltage_channel,[-1,-1,-1,source],f'GRID{b}')
            for lid in self.loads:
                label = f'{b}_{lid}'
                loc = {k:call(p.lmodind,b,lid,'CHARAC',k) for k in
                       (('CON',) if lid=='7' else ('CON','STATE','VAR'))}
                assert bg!=loc['CON']
                meta['indices'][label]=loc
                if lid=='2':
                    for off,hz in [(120,62.),(122,61.5),(125,58.),(127,58.5)]:
                        assert abs(call(p.dsrval,'CON',loc['CON']+off)-hz*BASE_HZ/60.)<1e-5
                if self.kind=='single' and lid in IDS:
                    for offset in (5,6):
                        assert call(p.dsrval,'CON',loc['CON']+offset)==0.
                if self.lean:
                    continue
                if lid!='2':
                    for num,key in enumerate('PQ',1):
                        call(p.load_array_channel,[-1,num,b],lid,key+label)
                if lid=='7':
                    continue
                if lid=='2':
                    call(p.var_channel,[-1,loc['VAR']+3],'ON'+label)
                    call(p.state_channel,[-1,loc['STATE']+3],f'FMEAS{b}')
                elif lid=='4':
                    self.extra(b,lid,loc)
                elif self.kind=='wecc':
                    if self.no_uv:
                        for off in (47,52):
                            call(p.change_ldmod_con,b,'5','CMLDBLU2',off+1,0.)
                            assert call(p.dsrval,'CON',loc['CON']+off)==0.
                    for name,off in [('STAT',25),('BASE',0)]:
                        call(p.var_channel,[-1,loc['VAR']+off],name+str(b))
                    for i,typ in enumerate('ABC'):
                        suffix = typ+str(b)
                        call(p.state_channel,[-1,loc['STATE']+4+6*i],'W'+suffix)
                        for k,off in [('MP',31+2*i),('MQ',32+2*i),('RAT',79+16*i),('TE',71+16*i),
                                      ('TL',80+16*i),('FR',83+16*i),('INI',63+i)]:
                            call(p.var_channel,[-1,loc['VAR']+off],k+suffix)
                else:
                    suffix = IDS[lid]+str(b)
                    call(p.state_channel,[-1,loc['STATE']+4],'W'+suffix)
                    for k,off in [('MQ',1),('RAT',10),('TE',2),('TL',11),('COMP',0)]:
                        call(p.var_channel,[-1,loc['VAR']+off],k+suffix)


if __name__=='__main__':
    jobs=json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    diagnostic = Path(sys.argv[1]).stem=='limits'
    sim.template()
    call(p.psseinit,20000)
    try:
        for lib in (sim.DLL,ROOT/'local'/'drive'/'xvfd.dll'):
            os.chdir(lib.parent)
            call(p.addmodellibrary,lib.name)
        os.chdir(ROOT)
        for j in jobs:
            call(p.delete_all_plot_channels)
            sites=Five(j.pop('kind'),j.pop('drive',{}),j.pop('lean',False),
                       j.pop('no_uv',False),j.pop('angles',False))
            sim.run(plan='C',sites=sites,output=RAW,measure=True,**j)
            with np.load(RAW/j['tag']/'trace.npz') as data:
                ok = all(np.all(np.isfinite(a)) for a in data.values())
                if not ok:
                    print('NONFINITE CHANNELS',j['tag'],flush=True)
                    if not diagnostic:
                        raise ValueError(j['tag'])
    finally:
        p.pssehalt_2()
