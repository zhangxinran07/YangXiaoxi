"""Finite-pulse frequency response and independent sinusoidal validation."""
import numpy as np
from identify import trace, projection, LINES


def channels(data, pair):
    a,b = pair
    return np.column_stack([data['relative'][:,a-30]-data['relative'][:,b-30],
                            *[data[k] for k in LINES]])


def response(tag, pair, freqs):
    t,d,cfg = trace(tag,rate=500)
    x = d['P'+str(cfg['bus_in'])] * 100
    y = channels(d,pair)
    baseline = (t>1)&(t<1.98)
    x -= x[baseline].mean()
    y -= y[baseline].mean(axis=0)
    use = (t>=1.9)&(t<=16.1)
    win = np.minimum(1.,(16.1-t[use])/2.)
    # Input is the observed load change, not its setpoint.
    data = np.column_stack([x,y])[use]*win[:,None]
    a = []
    for chunk in np.array_split(freqs, max(1,len(freqs)//40)):
        a.append(np.exp(-2j*np.pi*np.outer(chunk,t[use]-2.)) @ data)
    r = np.vstack(a)
    return r[:,1:]/r[:,:1]


def tone(tag,pair,last=10):
    t,d,c = trace(tag)
    y = channels(d,pair)
    stop = 2.+c['duration']
    use = (t>=stop-last)&(t<stop)
    ins = np.column_stack([d['P'+str(b)] for b in (4,20,21)])*100.
    a = projection(t[use]-2,ins[use],c['freq'])
    out = projection(t[use]-2,y[use],c['freq'])
    return a,out


if __name__ == '__main__':
    from scipy.signal import find_peaks
    import sys
    pair = tuple(map(int,sys.argv[1:]))
    freqs = np.arange(.2,2.21,.01)
    for tag in ('b4','b20','b21'):
        h = response(tag,pair,freqs)
        for j in (0,1,2):
            g = abs(h[:,j])
            peaks = find_peaks(g, distance=10, prominence=g.max()*.05)[0]
            print(tag, ('relative',*LINES)[j],[(round(freqs[i],3),round(g[i],4)) for i in peaks])
