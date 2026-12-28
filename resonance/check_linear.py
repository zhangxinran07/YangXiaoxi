"""Export LSYSAN A matrices and EIGP roots from the PSS/E 35 ASTR runs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

BASE = Path(__file__).resolve().parents[1]/'local'/'experiments'
exe = Path(os.environ.get('PSSPY_PATH', r'D:\Program Files\PTI\PSSE35\35.5\PSSPY39')).parent / 'PSSBIN' / 'LSYSAN35.exe'


def export(tag):
    folder = BASE/tag
    for pages in ((9,12) if tag=='linearSmall' else (8,12)):
        with tempfile.TemporaryDirectory() as wd:
            shutil.copyfile(folder/'case.lsa', Path(wd)/'case.lsa')
            commands = ['BCAS','case.lsa','1','0','EIGN','DIAG','1','MLIS','2','mat.txt','',
                        'EIGP','1','2','eig.txt','']+['1']*pages+['STOP','']
            try:
                with (folder/'console.log').open('wb') as fp:
                    code = subprocess.run([str(exe)],cwd=wd,input='\n'.join(commands).encode('ascii'),
                                          stdout=fp,stderr=subprocess.STDOUT,timeout=8).returncode
            except subprocess.TimeoutExpired:
                continue
            done = []
            for name in ['omit.txt','mat.txt','eig.txt']:
                f = Path(wd)/name
                if f.exists() and f.stat().st_size:
                    shutil.copyfile(f,folder/name)
                    done.append(name)
            print('LSYSAN',tag,code,done,flush=True)
            if 'mat.txt' in done and 'eig.txt' in done and code==0:
                return
    raise RuntimeError('LSYSAN export incomplete')


if __name__ == '__main__':
    for tag in sys.argv[1:]:
        export(tag)
