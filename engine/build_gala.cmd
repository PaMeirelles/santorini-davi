@echo off
rem Davi 12 Gala: Mirage + Paladini 23 Swing's clock. MSVC x64 /O2 /MD, like build.cmd.
rem usage: build_gala.cmd OUT_NAME TABLE SCALE TAIL   (12.0.0: 0 110 30; 12.1.0: 1 100 20)
setlocal
if "%LIBTORCH%"=="" set "LIBTORCH=C:\Users\rafae\CLionProjects\santorini2025\extern\libtorch"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0"
if not exist build\%1 mkdir build\%1
cl /nologo /std:c++20 /O2 /MD /EHsc /DNOMINMAX /DNDEBUG /permissive- /bigobj /W0 ^
  /DGALA_TABLE=%2 /DGALA_SCALE=%3 /DGALA_TAIL=%4 ^
  /I"%LIBTORCH%\include" /I"%LIBTORCH%\include\torch\csrc\api\include" ^
  src\main.cpp src\board.cpp src\moves.cpp /Fo:build\%1\ /Fe:build\%1\%1.exe ^
  /link /INCLUDE:?warp_size@cuda@at@@YAHXZ /LIBPATH:"%LIBTORCH%\lib" torch.lib torch_cpu.lib c10.lib torch_cuda.lib c10_cuda.lib
exit /b %errorlevel%
