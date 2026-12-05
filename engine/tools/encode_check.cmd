@echo off
rem Build engine\build\encode_check.exe (needs LibTorch headers and libs, as build.cmd).
setlocal
if "%LIBTORCH%"=="" set "LIBTORCH=C:\Users\rafae\CLionProjects\santorini2025\extern\libtorch"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0\.."
if not exist build\enc mkdir build\enc
cl /nologo /std:c++20 /O2 /MD /EHsc /DNOMINMAX /DNDEBUG /permissive- /bigobj /W0 ^
  /I"%LIBTORCH%\include" /I"%LIBTORCH%\include\torch\csrc\api\include" /Isrc ^
  tools\encode_check.cpp src\board.cpp src\moves.cpp /Fo:build\enc\ /Fe:build\encode_check.exe ^
  /link /LIBPATH:"%LIBTORCH%\lib" torch.lib torch_cpu.lib c10.lib
exit /b %errorlevel%
