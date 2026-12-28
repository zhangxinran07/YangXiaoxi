"""Summaries only. Source measurements remain local."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_signals import measured_series


def spectra(path):
    t,y,stamped = measured_series(path)
    if not stamped:
        raise ValueError("Require original timestamps")
    periods = []
    for a in np.arange(0, t[-1]-60, 60):
        left = max(0,np.searchsorted(t,a)-1)
        right = np.searchsorted(t,a+60)+1
        if np.max(np.diff(t[left:right])) > .5:
            continue
        v = np.interp(a+np.arange(600)/10,t,y)
        periods.append(v)
    f,sd = periodogram(np.array(periods),fs=10,window='hann',detrend='linear')
    return f,sd


def describe(path, freqs):
    f, sd = spectra(path)
    print('60s windows',len(sd))
    rows = []
    for freq in freqs:
        diff = abs(f-freq)
        mask = diff<=.025
        side = (diff>=.05)&(diff<=.15)
        peak = sd[:,mask].max(axis=1)
        background = sd[:,side].mean(axis=1)
        band = np.sqrt(sd[:,mask].sum(axis=1)*(f[1]-f[0]))
        rows.append(dict(center_Hz=freq,windows=len(sd),bins=mask.sum(),
                         median_rms_MW=np.median(band),p95_rms_MW=np.percentile(band,95),
                         over_10x=int((peak>10*background).sum())))
    return pd.DataFrame(rows)


def archive_bands(path):
    # Only use data_ma.pkl produced by your own local main.py run.
    df=pd.read_pickle(path)
    d=df.loc[(df.iloc[:,0]>=50)&(df.iloc[:,0]<200)]
    rows=[]
    for col in d.filter(regex="INJECT|POWR 16 TO 17|POWR 16 TO 19"):
        x=d[col].to_numpy()*(100 if 'INJECT' in col else 1)
        f,p=periodogram(x,fs=100.,window='hann',detrend='linear')
        band=(f>.94)&(f<1.10)
        rows.append(dict(channel=col,peak_Hz=f[np.argmax(p)],rms_band_MW=np.sqrt(p[band].sum()/150),
                         power_fraction_pct=100*p[band].sum()/p.sum()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from results import save
    if len(sys.argv)>1:
        print(save('measured',describe(sys.argv[1],[.2,1.02,1.038])).to_string(index=False))
    print(save('original',archive_bands(Path(__file__).resolve().parents[1]/'data_ma.pkl')).to_string(index=False))
