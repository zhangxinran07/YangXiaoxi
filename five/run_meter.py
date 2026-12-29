"""Small-signal tests of single-cage stations. Launch via resonance/queue_run.py."""
from pathlib import Path
import sys,os,shutil,json
import numpy as np
from scipy.signal import sosfiltfilt,butter
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'local'/'single50'
from run_five import Five,sim,p,call


class Metered(Five):
    def add_probes(self):
        super().add_probes()
        if p.loddt2(16,'3','MVA','ACT')[0]==0:
            raise ValueError('occupied')
        call(p.load_data_6,16,'3',[1,sim._i,sim._i,sim._i,1,sim._i,sim._i],[0.]*8)


def simulate(tag,seed):
    out=HERE/tag
    out.mkdir(exist_ok=True,parents=True)
    os.chdir(out)
    print('BEGIN',tag,flush=True)
    for name,src in [('base.sav','ieee39_RE.sav'),('base.dyr','IEEE39_RE.dyr'),('loads.dyr','ieee39_RE_ieee39_RE_motorD_Stall_enabled.dyr')]:
        shutil.copyfile(ROOT/'Cases'/'IEEE39'/src,name)
    station=Metered('single',{},False,angles=True)
    call(p.delete_all_plot_channels)
    m=sim.setup(1.,.001,filter_time=.008,station=station)
    Path('meta.json').write_text(json.dumps(m))
    def run(t):
        call(p.run,0,float(t),0,1,0)
    run(2.)
    n=1000
    rng=np.random.default_rng(seed)
    sos=butter(4,3.0 if seed==621 else 2.2,fs=100,output='sos')
    y=sosfiltfilt(sos,rng.normal(size=(2,n)))
    y=(y-y.mean(axis=1,keepdims=True))/y.std(axis=1,keepdims=True)
    y=np.clip(y,-2.25,2.25)*np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])/50.,0.,1.)
    for i,(a,b) in enumerate(y.T):
        call(p.load_chng_6,16,'3',[],[float(40*a),float(85*b),0.,0.,0.,0.,sim._f,sim._f])
        run(2+(i+1)*.01)
    run(13.)
    f=sim.dyntools.CHNF(str(out/'data.out'))
    _,labels,data=f.get_data()
    x={('t' if i=='time' else name):np.asarray(data[i]) for i,name in labels.items()}
    assert all(np.isfinite(z).all() for z in x.values())
    print('DONE',tag,x['V121'].min(),x['V121'].max(),x['ON121_2'].min(),x['ON121_4'].min(),flush=True)
    np.savez('trace.npz',**x)
    os.chdir(ROOT)

if __name__=='__main__':
    sim.template()
    call(p.psseinit,20000)
    try:
        for lib in (sim.DLL,ROOT/'local'/'drive'/'xvfd.dll'):
            os.chdir(lib.parent)
            call(p.addmodellibrary,lib.name)
        for tag,seed in [('train',621),('test',917)]:
            simulate(tag,seed)
    finally:
        p.pssehalt_2()
