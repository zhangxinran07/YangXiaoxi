"""IEEE39_RE, 50 Hz. Convert the site's WECC data to explicit Type 1 CIM6BL inputs."""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'drive'),str(ROOT/'hybrid')]
from site_models import BUSES, motor, electronic
from xvfd import parameters

BASE_HZ = 50.
RAW = ROOT/'local'/'five50'
OUT = ROOT/'reference'/'five'
IDS = {'5':'A','6':'B','8':'C'}


def layout(kind):
    s = {'2':.60,'4':.20}
    if kind=='wecc':
        return dict(s,**{'5':.20})
    if kind not in ('five','six','single'):
        raise ValueError(kind)
    s.update({'5':.075,'6':.075,'7':.05})
    if kind=='six':
        s['6']=s['8']=.0375
    return s


def circuit(ra,ls,lp,lpp,tp,tpp,xa):
    # Xa is not uniquely determined by the transient parameters.
    if not 0<xa<(lpp or lp)<ls or not 0<lp<ls or tp<=0:
        raise ValueError('invalid reactances')
    omega = 2*math.pi*BASE_HZ
    xm = ls-xa
    x1 = 1/(1/(lp-xa)-1/xm)
    r1 = (x1+xm)/(omega*tp)
    r2=x2=0.
    if lpp:
        if lpp>=lp or tpp<=0:
            raise ValueError('double cage')
        x2 = 1/(1/(lpp-xa)-1/(lp-xa))
        r2 = (x2+lp-xa)/(omega*tpp)
    return [ra,xa,xm,r1,x1,r2,x2]


def cim(lid,kind):
    m = motor('C')
    k = 38+20*'ABC'.index(IDS[lid])
    lf,ra,ls,lp,lpp,tp,tpp,h,n = m[k:k+9]
    if kind in ('five','single') and lid=='6':
        assert m[58:65]==m[78:85] and m[66]==m[86]
        h = (m[19]*m[65]/m[58]+m[20]*m[85]/m[78])/(m[19]/m[58]+m[20]/m[78])
    if kind=='single':
        lpp=tpp=0.  # Keep X', T', LF, torque law and aggregate H, remove cage 2.
    eq = circuit(ra,ls,lp,lpp,tp,tpp,(lpp or lp)/2)
    assert n in (0,2)
    return eq+[0.,0.,0.,0.,0.,1/lf,h,0.,0.,0.,n/2,0.,0.,2.,1-n/2,0.]


def meter_buses(kind):
    return {b:100+b for b in BUSES} if kind=='single' else {}


def records(kind,changes):
    terminals = meter_buses(kind)
    m = motor('C')
    assert m[26]==1 and m[31]==0
    rows = []
    for source in BUSES:
        b = terminals[source] if terminals else source
        for lid in layout(kind):
            if lid=='2':
                header = f"{b} 'USRLOD' '2' 'PERCBL' 12 1 2 175 33 250 0\n0 0"
                data = electronic('split',source,lid)
                # Preserve relative pickup thresholds of the 60 Hz bridge sample.
                for off in (120,122,125,127):
                    data[off] *= BASE_HZ/60.
            elif lid=='4':
                header = f"{b} 'USRLOD' '4' 'XVFDBL' 12 1 0 15 5 3 0"
                data = parameters(changes)
            elif kind=='wecc':
                header = f"{b} 'USRLOD' '5' 'CMLDBLU2' 12 1 2 133 27 146 48\n0 0"
                data = m
            elif lid=='7':
                header = f"{b} 'IEELBL' '7'"
                data = [m[28],m[30],0.,1.,0.,0.,0.,0.,2.,1.,0.,2.,1.,0.]
            else:
                header = f"{b} 'CIM6BL' '{lid}' 1"
                data = cim(lid,kind)
                assert len(data)==23
            rows.append(header)
            rows.append('\n'.join(' '.join(f'{v:.10g}' for v in data[i:i+8])
                                   for i in range(0,len(data),8))+' /')
    return '\n'.join(rows)+'\n'
