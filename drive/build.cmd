@echo off
setlocal
if not defined PSSE35_HOME set "PSSE35_HOME=D:\Program Files\PTI\PSSE35\35.5"
if not defined IFX_HOME set "IFX_HOME=C:\Program Files (x86)\Intel\oneAPI\compiler\latest"
if not defined VCVARS64 set "VCVARS64=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 1
set "PATH=%IFX_HOME%\bin;%PATH%"
set "LIB=%IFX_HOME%\lib;%PSSE35_HOME%\PSSLIB;%LIB%"
set "INCLUDE=%IFX_HOME%\include;%INCLUDE%"
if not exist "%~dp0..\local\drive" mkdir "%~dp0..\local\drive"
pushd "%~dp0..\local\drive"
ifx /nologo /O2 /fp:precise /libs:dll /dll /I"%PSSE35_HOME%\PSSLIB" ..\..\drive\xvfd.f90 /link /out:xvfd.dll psseng.lib dsmdl.lib dstbl.lib
set "rc=%errorlevel%"
popd
exit /b %rc%
