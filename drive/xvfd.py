"""Parameter order is the CON layout of XVFDBL (zero-based)."""
from math import isfinite

DEFAULTS = dict(Ti=.008, Tdc=.04, H=.30, Ke=3., Imax=1.25, Kw=8.,
                Tmax=1.3, alpha=2., Elo=.50, Ehi=.90, Te=.010,
                Vtrip=.60, delay=.020, Etrip=.42, Tv=.020)
STATES = ('IG','ED','WD','TD','VF')


def parameters(changes):
    if changes.keys()-DEFAULTS.keys():
        raise ValueError(changes)
    c = dict(DEFAULTS, **changes)
    if not all(isfinite(v) and v>=0 for v in c.values()):
        raise ValueError(c)
    if not (0 < c['Etrip'] < c['Elo'] < c['Ehi'] < 1 and min(c['Tmax'],c['Imax'])>=1
            and min(c[k] for k in ('Ti','Tdc','H','Te','Tv','Ke'))>0):
        raise ValueError(c)
    return list(c.values())
