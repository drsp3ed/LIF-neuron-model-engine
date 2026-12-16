@echo off
rem Build the flybrain modules with MSVC + the CMake/Ninja that ship with VS 2022.
rem   build.bat          AVX2 build, .pyd files copied to python\
rem   build.bat noavx2   portable build (as on the Pi), copied to python_noavx2\
setlocal
set VS=C:\Program Files\Microsoft Visual Studio\2022\Community
set PY=C:\Users\salah\miniconda3\envs\brian2\python.exe
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
cd /d "%~dp0"
set BDIR=build
set OUT=python
set AVX=ON
if /i "%1"=="noavx2" (
  set BDIR=build_noavx2
  set OUT=python_noavx2
  set AVX=OFF
)
cmake -S . -B %BDIR% -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLYBRAIN_AVX2=%AVX% -DPython_EXECUTABLE="%PY%" || exit /b 1
cmake --build %BDIR% || exit /b 1
if not exist %OUT% mkdir %OUT%
copy /y %BDIR%\flybrain*.pyd %OUT%\ >nul || exit /b 1
echo Build OK (AVX2 %AVX%, modules in %OUT%\)
