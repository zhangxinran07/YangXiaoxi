"""NERC LMWG July 2026, scenario 1, slides 77-79, on the ISO-NE v2 bridge."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'perc1'))
from station import BUSES, params, DLL, template

RAW = ROOT / 'local' / 'split'
OUT = ROOT / 'reference' / 'split'


def parts(strategy):
    if strategy == 'ups':
        return [('2', 1.)]
    if strategy not in ('split','hold','stay','fast','stagger','fast_stagger','slow','wide','wide_fast'):
        raise ValueError(strategy)
    return [('2', .90), ('4', .10)]  # ID 3 stays reserved for external probes


def settings(strategy, bus, lid):
    v = params('ups')
    if lid == '4':
        # Copy the screenshot's numeric settings, not the approximate diagram label.
        v[:5] = [.60, .02, 9999., .75, 9999.]
        v[170] = .8
    elif lid == '2':
        if strategy == 'hold':
            v[2] = 9999.
        if strategy in ('fast', 'fast_stagger', 'wide_fast'):
            v[4] = .5
        if strategy in ('stagger', 'fast_stagger'):
            v[2] += 3 * BUSES.index(bus)
        if strategy == 'slow':
            v[4] = 20.
    else:
        raise ValueError(lid)
    if strategy in ('wide', 'wide_fast'):
        v[108] = 1.10  # Sensitivity to the bridge template's upper reconnection threshold.
    if strategy == 'stay':
        v[0] = 0.  # Counterfactual: disable only the low-voltage cessation threshold.
    return v


def records(strategy):
    rows = []
    for bus in BUSES:
        for lid, _ in parts(strategy):
            v = settings(strategy, bus, lid)
            body = '\n'.join(' '.join(f'{x:.9g}' for x in v[i:i+8]) for i in range(0,len(v),8))
            rows.append(f"{bus} 'USRLOD' '{lid}' 'PERCBL' 12 1 2 175 33 250 0\n0 0\n{body} /\n")
    return ''.join(rows)
