"""Estimate poles using a block Hankel matrix built from simultaneous generator speeds."""
from pathlib import Path
import json
import os
import numpy as np
from scipy.linalg import svd
from scipy.signal import resample_poly

HOME = Path(__file__).resolve().parents[1]
RAW = HOME / 'local' / 'experiments'
SPEEDS = [f'SPD{i}' for i in range(30,40)]
LINES = ['L16_17','L16_19','L17_18','L2_3','L3_4','L4_14','L21_22']


def trace(tag, rate=100):
    if os.getenv('YXX_USE_REFERENCE')=='1':
        with np.load(HOME/'reference'/'resonance'/'synthetic.npz',allow_pickle=False) as z:
            info=json.loads(str(z[tag+'_info']))
            fields=z['fields'].tolist()
            a=z[tag+'_'+str(rate)]
        if fields[0]!='relative' or a.shape[1]!=len(fields)+9 or not np.isfinite(a).all():
            raise ValueError('Invalid reference trace')
        d={k:a[:,i+10] for i,k in enumerate(fields[1:])}
        d['relative']=a[:,:10]
        return np.arange(len(a))/rate,d,info
    path = RAW / tag
    info = json.loads((path / 'meta.json').read_text())
    with np.load(path / 'trace.npz') as raw:
        t = raw['t']
        if np.any(np.diff(t) < 0) or np.diff(t).max() > 1.1*info['dt']:
            raise ValueError(f'Invalid time intervals in {tag}')
        keep = np.r_[np.diff(t) > 1.e-6, True]
        time = np.arange(round(t[-1]*rate)+1) / rate
        d = {k: np.interp(time,t[keep], raw[k][keep]) for k in raw if k != 't'}
    if not all(np.isfinite(a).all() for a in d.values()):
        raise ValueError(f'Missing data in {tag}')
    v = np.stack([d[s] for s in SPEEDS],axis=1)*60000.  # mHz
    d['relative'] = v-v.mean(axis=1,keepdims=True)
    return time, d, info


def mac(a,b):
    """Complex modal assurance criterion. Phase and scale invariant."""
    return float(abs(np.vdot(a,b))**2 / (np.vdot(a,a).real*np.vdot(b,b).real))


def modes(y, fs=100, rank=18, lag=2.5):
    # Channels in physical units, no per-channel normalization.
    q = fs//25
    x = resample_poly(y,1,q,axis=0,padtype='line') if q>1 else y
    h = int(lag*fs/q)
    # Row blocks are x(t), x(t+1), ..., so shifted SVD basis estimates discrete dynamics.
    hankel = np.lib.stride_tricks.sliding_window_view(x,h,axis=0).transpose(2,1,0)
    block = hankel.reshape(-1,hankel.shape[-1])
    u,s,_ = svd(block,full_matrices=False,lapack_driver='gesdd')
    u = u[:,:rank] * np.sqrt(s[:rank])
    n = x.shape[1]
    z,w = np.linalg.eig(np.linalg.lstsq(u[:-n],u[n:],rcond=None)[0])
    lam = np.log(z.astype(complex))*fs/q
    basis = u[:n] @ w
    tm = np.arange(len(x))*q/fs
    design = (np.exp(np.outer(tm,lam))[:,None,:]*basis[None,:,:]).reshape(-1,len(z))
    norms = np.maximum(np.linalg.norm(design,axis=0),1e-20)
    coef = np.linalg.lstsq(design/norms,x.ravel(),rcond=None)[0] / norms
    ans = []
    for k, pole in enumerate(lam):
        freq = pole.imag/(2*np.pi)
        if not .15 < freq < 3.:
            continue
        shape = basis[:,k] * coef[k]
        ans.append(dict(hz=freq, decay=-pole.real, damping=-pole.real/abs(pole)*100,
                        amp=2*np.linalg.norm(shape), shape=shape))
    return sorted(ans,key=lambda m:-m['amp'])


def fit(tag, start=2.26, end=11., rank=18, lag=2.5):
    t,d,meta = trace(tag)
    return modes(d['relative'][(t>=start)&(t<end)],rank=rank,lag=lag)


def projection(t,y,f):
    """Complex phasor, including a nuisance intercept and linear trend."""
    a = 2*np.pi*f*t
    co = np.linalg.lstsq(np.column_stack([np.cos(a),np.sin(a),t-t.mean(),np.ones(len(t))]),
                          y, rcond=None)[0]
    return co[0]-1j*co[1]


if __name__ == '__main__':
    import sys
    for tag in sys.argv[1:]:
        t,d,meta = trace(tag)
        print(tag,'duration',t[-1],'max relative (mHz)',np.max(abs(d['relative'])),
              'before',np.max(abs(d['relative'][t<1.95])),
              'end',np.max(abs(d['relative'][-100:])))
        for m in fit(tag)[:7]:
            print('  %.5f Hz %7.3f%% %.5f mHz' % (m['hz'],m['damping'],m['amp']),
                  np.argmax(abs(m['shape']))+30)
