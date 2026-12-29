"""Explicit load IDs for paired UPS, VFD and induction motor experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'split'))
from model import settings, BUSES, template, DLL

RAW = ROOT/'local'/'hybrid'
OUT = ROOT/'reference'/'hybrid'
SHARES = {'A':(.90,.10,0.), 'B':(.60,0.,.40), 'C':(.60,.20,.20)}


def shares(plan):
    return {k:v for k,v in zip(('2','4','5'),SHARES[plan]) if v}


def motor(plan, torque='mixed'):
    # Reuse the project's Bus 4 motor electrical data, without changing ID 1.
    path = next((ROOT/'Cases'/'IEEE39').glob('*motorD_Stall_enabled.dyr'))
    body = path.read_text().split("4      'USRLOD' 1 'CMLDBLU2'",1)[1].split('/')[0]
    values = list(map(float,body.replace(',',' ').split()))
    assert values[:9] == [12,1,2,133,27,146,48,0,0]
    v = values[9:]
    assert len(v) == 133
    weight = shares(plan)['5']
    # 5 percentage points of the entire site remain static in both B and C.
    total = (weight-.05)/weight
    v[18:23] = [total*.5,total*.25,total*.25,0.,0.]
    v[8] = 0.  # No distribution feeder, transformer or LTC on this incremental ID.
    if torque == 'square':
        v[46] = 2.
    elif torque == 'constant':
        v[66] = v[86] = 0.
    elif torque == 'static':
        v[18:23] = [0.]*5
    elif torque != 'mixed':
        raise ValueError(torque)
    return v


def electronic(policy,b,lid):
    if policy in ('online','early_high'):
        v = electronic('ride' if policy=='online' else 'early',b,lid)
        if lid=='2':
            v[20] = 1.19  # Move only the first UPS overvoltage threshold, paired sensitivity.
        return v
    if policy in ('split','fast','stagger','hold'):
        return settings(policy,b,lid)
    v = settings('split',b,lid)
    if policy == 'stay':
        if lid == '2':
            v[0] = 0.
    elif policy == 'ride':
        if lid == '2':
            # Disable all four low-voltage stages, not only Vcease.
            for off in (0,96,98,100):
                v[off] = 0.
    elif policy == 'early':
        if lid == '2':
            v[2],v[3],v[4] = .02,.75,.2
            v[108] = 1.1
    else:
        raise ValueError(policy)
    return v


def records(plan,policy,torque,drive=None):
    lines = []
    for b in BUSES:
        for lid in shares(plan):
            if lid == '4' and drive is not None:
                lines.append(f"{b} 'USRLOD' '4' 'XVFDBL' 12 1 0 15 5 3 0")
                lines.append(' '.join(f'{x:.9g}' for x in drive)+' /')
                continue
            if lid == '5':
                v = motor(plan,torque)
                header = "'CMLDBLU2' 12 1 2 133 27 146 48"
            else:
                v = electronic(policy,b,lid)
                header = "'PERCBL' 12 1 2 175 33 250 0"
            lines.append(f"{b} 'USRLOD' '{lid}' {header}\n0 0")
            lines.append('\n'.join(' '.join(f'{p:.10g}' for p in v[i:i+8]) for i in range(0,len(v),8))+' /')
    return '\n'.join(lines)+'\n'
