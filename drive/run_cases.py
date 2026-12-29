"""PSS/E 35.5. Launch through resonance/queue_run.py only."""
import json
import os
from pathlib import Path
import sys
from xvfd import STATES, parameters

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hybrid'))
import run as sim

RAW = sim.ROOT/'local'/'drive'


class DriveSites(sim.Sites):
    def __init__(self,changes):
        super().__init__('C','split','mixed')
        self.values = parameters(changes)

    def dyr(self):
        return sim.records(self.plan,self.policy,self.torque,self.values)

    def extra(self,b,lid,loc):
        if lid!='4':
            return False
        for k,val in enumerate(self.values):
            got = sim.call(sim.p.dsrval,'CON',loc['CON']+k)
            assert abs(got-val)<1e-6
        for k,name in enumerate(STATES):
            sim.call(sim.p.state_channel,[-1,loc['STATE']+k],f'{name}{b}_4')
        sim.call(sim.p.var_channel,[-1,loc['VAR']+1],f'ON{b}_4')
        return True


if __name__=='__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
    sim.template()
    sim.call(sim.p.psseinit,20000)
    try:
        for lib in (sim.DLL,RAW/'xvfd.dll'):
            os.chdir(lib.parent)
            sim.call(sim.p.addmodellibrary,lib.name)
        os.chdir(sim.ROOT)
        for j in jobs:
            changes = j.pop('drive',None)
            sites = DriveSites(changes) if changes is not None else None
            sim.run(plan='C',sites=sites,output=RAW,**j)
    finally:
        sim.p.pssehalt_2()
