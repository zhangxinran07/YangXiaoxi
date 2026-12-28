"""Generate bus-specific records from the ISO-NE v2 bridge package template."""
from pathlib import Path
import hashlib
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'local'/'nerc'/'udm.zip'
DLL=PACKAGE.parent/'PERC2_V35_V2.dll'
ARCHIVE_SHA='ea25d1da163a33608a36e81dc4ebc91a57bc5f813f6c9a3a8af37102ce2f8844'
LIBRARY_SHA='e998b5627e33913c30197f2bdd0028fb45f3a543c4504ce4adacf7d5e187bfbd'
BUSES=(4,20,21)


def template():
    if hashlib.sha256(PACKAGE.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('Unexpected model package revision')
    with zipfile.ZipFile(PACKAGE) as z:
        lines=z.read('MYPERC2_V2_sample.dyr').decode('ascii').splitlines()
        lib=z.read(DLL.name)
        if hashlib.sha256(lib).hexdigest()!=LIBRARY_SHA:
            raise ValueError('Unexpected PSSE35 library')
        if not DLL.exists() or DLL.read_bytes()!=lib:
            DLL.write_bytes(lib)
    rows=[s.strip().rstrip('/').split() for s in lines if s.strip() and not s.startswith('@')]
    if rows[0][3:]!=["'PERCBL'",'12','1','2','175','33','250','0'] or rows[1]!=['0','0']:
        raise ValueError('Unexpected DYR layout')
    values=[float(x) for row in rows[2:] for x in row]
    assert len(values)==175
    return values


def params(profile):
    v=template()
    # NERC LMWG July 2026, slide 78. Match normal-range UPS controls and low-voltage settings.
    if profile not in ('ups','droop','fast','slow','z'):
        raise ValueError(profile)
    v[0:6]=[.7,.02,5.,.9,10.,0.]
    v[11:20]=[0.,1.,1.,0.,0.,0.,.02,2.,0.]
    v[164:175]=[1.,1.,0.,0.,.02,0.,.5,0.,.02,0.,0.]
    if profile=='droop':
        v[5]=1.
    if profile=='z':
        v[11]=2.
    if profile in ('fast','slow'):
        v[17]=v[168]=.01 if profile=='fast' else .04
    return v


def records(profile):
    v=params(profile)
    body='\n'.join(' '.join(f'{x:.9g}' for x in v[i:i+8]) for i in range(0,len(v),8))
    return ''.join(f"{bus} 'USRLOD' '2' 'PERCBL' 12 1 2 175 33 250 0\n0 0\n{body} /\n" for bus in BUSES)
