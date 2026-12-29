"""Synthetic checks of rating, LF and H. Requires individual motor channels."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from metrics import OUT, BUSES, read
from design import cim


def estimate_base(p,q,v,params):
    """Fit slip from gross Q/P assuming the known Type 1 circuit, low-slip branch."""
    ra,xa,xm,r1,x1,r2,x2 = params[:7]

    def power(s):
        y = 1/(1j*xm)+1/(r1/s+1j*x1)
        if r2:
            y += 1/(r2/s+1j*x2)
        return v*v/np.conj(ra+1j*xa+1/y)

    def mismatch(s):
        z = power(s)
        return z.imag/z.real-q/p

    samples = np.linspace(.00001,1,10001)
    roots = np.flatnonzero(np.diff(np.signbit(mismatch(samples))))
    if not len(roots):
        raise ValueError('no physical slip on (0,1)')
    i = roots[0]
    slip = brentq(mismatch,samples[i],samples[i+1])
    return slip,p/power(slip).real,len(roots)


def rows():
    for kind in ('wecc','six','five'):
        x,c = read('Sfine_'+kind)
        t = x['t']
        for b in BUSES:
            for lid,ty in [('5','A'),('6','B'),('8','C')]:
                if ty=='C' and kind=='five':
                    continue
                key = f'{ty}{b}'
                p,q,v,base = (x[k][0] for k in ('MP'+key,'MQ'+key,f'V{b}','RAT'+key))
                w,te,tl = (x[k+key] for k in ('W','TE','TL'))
                params = cim(lid,kind)
                slip,rating,n = estimate_base(p,q,v,params)
                # Internal-state diagnostic, not terminal-only identification.
                use = (t[1:]>2)&(t[1:]<3.8)&(np.diff(t)>.0001)
                dw = np.diff(w)[use]
                net = te-tl
                impulse = (.5*np.diff(t)*(net[1:]+net[:-1]))[use]
                h = (dw@impulse)/(2*(dw@dw))
                yield dict(kind=kind,bus=b,motor='BC' if ty=='B' and kind=='five' else ty,
                           P0_MW=p,Q0_gross_Mvar=q,V0_pu=v,base_MVA=base,LF=p/base,
                           base_from_PQ_MVA=rating,LF_from_PQ=p/rating,
                           error_pct=100*(rating/base-1),slip0=1-w[0],slip_from_PQ=slip,
                           slip_roots=n,H_set=params[13],H_from_states=h)


if __name__=='__main__':
    pd.DataFrame(rows()).to_csv(OUT/'bases.csv',index=False,float_format='%.9g')
