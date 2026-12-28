"""Read LSYSAN text exports, verify dimensions and compare rotor speed shapes."""
import re
import numpy as np
from scipy.linalg import eig
from identify import fit, RAW, mac
from results import save


def matrix(path):
    parts=re.split(r'A MATRIX COLUMNS STARTING AT\s+(\d+)',path.read_text(errors='replace').split('B MATRIX COLUMNS')[0])
    labels={}
    for line in parts[0].splitlines():
        a=line.split()
        if len(a)==2 and a[0].isdigit() and a[1].isdigit():
            labels[int(a[0])-1]=(0,"other",a[1])
        if len(a)>4 and a[0].isdigit() and a[1].isdigit() and a[-1].startswith('K'):
            labels[int(a[0])-1]=(int(a[1]),a[-2],a[-1])
    A=np.full((len(labels),len(labels)),np.nan)
    for first,block in zip(parts[1::2],parts[2::2]):
        start=int(first)-1
        for line in block.splitlines():
            fields=line.split()
            if len(fields)>1 and fields[0].isdigit():
                A[int(fields[0])-1,start:start+len(fields)-1]=list(map(float,fields[1:]))
    if not len(A) or not np.all(np.isfinite(A)):
        raise ValueError('Incomplete A')
    return A,labels


def roots(path):
    raw=re.split(r'(?m)^\s*EIGENVALUE\s+\d+:',path.read_text(errors='replace'))[0]
    result={}
    for line in raw.splitlines():
        a=line.split()
        if len(a) in (3,5) and a[0].isdigit():
            result[int(a[0])]=complex(float(a[1]),float(a[2]) if len(a)==5 else 0)
    return np.array(list(result.values()))


def diagnose(tag, ref):
    A,labels=matrix(RAW/tag/'mat.txt')
    r=roots(RAW/tag/'eig.txt')
    if len(r)!=len(A):
        raise ValueError('Root count mismatch')
    w,v=eig(A)
    idx=sorted(i for i,(bus,model,k) in labels.items() if model=='GENTPJ1' and k=='K+4')
    assert len(idx)==10
    assert np.allclose(A[np.array(idx)+1,idx],2*np.pi*60,rtol=.002)
    rot=v[idx]-v[idx].mean(axis=0)
    mask=np.flatnonzero(abs(w.imag/(2*np.pi)-1.02)<.10)
    j=max(mask,key=lambda i:mac(rot[:,i],ref))
    root=r[np.argmin(abs(w[j]-r))]
    return dict(case=tag,order=len(A),hz=root.imag/(2*np.pi),damping_pct=-100*root.real/abs(root),
                shape_mac=mac(rot[:,j],ref),A_root_gap=abs(w[j]-root),
                max_real=r.real.max(),positive_count=int((r.real>.0001).sum()))


if __name__=='__main__':
    ref=min(fit('b20'),key=lambda m:abs(m['hz']-1.02))['shape']
    print(save('linear',[diagnose(tag,ref) for tag in ('linearZero','linearHalf','linearFull','linearSmall','linearTiny')]).to_string(index=False))
