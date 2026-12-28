"""Obtain the pinned bridge package from the public NERC LMWG git repository."""
import hashlib
import subprocess
import tempfile
from pathlib import Path
from station import PACKAGE, ARCHIVE_SHA, template

URL='https://dev.azure.com/nerc/_git/LMWG_Resources'
COMMIT='17f307c20b45b5997cfac5ee864cc2c406eb1265'
FILENAME='Data_Center_Model_PERC1/PSSE_34_35_36_bridge_data_center_UDM_model_v2.zip'


def fetch():
    if not PACKAGE.exists():
        with tempfile.TemporaryDirectory() as wd:
            def git(*args):
                return subprocess.check_output(['git','-c','credential.helper=',*args],cwd=wd)
            git('init','-q')
            git('remote','add','origin',URL)
            git('fetch','--depth=1','--filter=blob:none','origin',COMMIT)
            print(git('show',COMMIT+':Data_Center_Model_PERC1/Legal Disclaimer').decode('utf8'))
            data=git('show',COMMIT+':'+FILENAME)
            if hashlib.sha256(data).hexdigest()!=ARCHIVE_SHA:
                raise ValueError('Package differs from pinned version')
            PACKAGE.parent.mkdir(exist_ok=True,parents=True)
            PACKAGE.write_bytes(data)
    template()
    print('Verified',PACKAGE)


if __name__=='__main__':
    fetch()
