"""Launch one isolated PSS/E batch under an inter-project Windows mutex."""
import ctypes as c
from ctypes import wintypes as w
import os
import subprocess
import sys
import time


def main():
    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.argtypes = [c.c_void_p, w.BOOL, w.LPCWSTR]
    k.CreateMutexW.restype = w.HANDLE
    k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    k.WaitForSingleObject.restype = w.DWORD
    k.ReleaseMutex.argtypes = k.CloseHandle.argtypes = [w.HANDLE]
    name = os.environ.get("PSSE_MUTEX", r"Local\BUAA_PSSE_TURN_20261228")
    h = k.CreateMutexW(None, False, name)
    if not h:
        raise c.WinError()
    try:
        print(time.ctime(), "queued", sys.argv[1:], flush=True)
        while True:
            status = k.WaitForSingleObject(h, 600000)
            if status == 258:
                continue
            if status not in (0, 128):
                raise c.WinError()
            try:
                check = """Get-Process python*,psse*,lsysan* -ErrorAction SilentlyContinue |
                ForEach-Object {if ($_.Name -match '^(psse|lsysan)' -or
                    $_.Modules.ModuleName -match '^(psseng|psspy)') { $_.Id }}"""
                other = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", check+";exit 0"],
                                                timeout=35).strip()
                if not other:
                    print(time.ctime(), "acquired", flush=True)
                    code = subprocess.call([sys.executable, "-B"] + sys.argv[1:])
                    break
                print("waiting for", other, flush=True)
            finally:
                k.ReleaseMutex(h)
            time.sleep(8)
    finally:
        k.CloseHandle(h)
        print(time.ctime(), "released", flush=True)
    time.sleep(6)
    return code


if __name__ == "__main__":
    sys.exit(main())
