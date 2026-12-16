@echo off
rem Build the flybrain modules with MSVC + the CMake/Ninja that ship with VS 2022.
rem The .pyd files end up in python\ next to the tests.
setlocal
set VS=C:\Program Files\Microsoft Visual Studio\2022\Community
set PY=C:\Users\salah\miniconda3\envs\brian2\python.exe
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
cd /d "%~dp0"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="%PY%" || exit /b 1
cmake --build build || exit /b 1
copy /y build\flybrain*.pyd python\ >nul || exit /b 1
echo Build OK
