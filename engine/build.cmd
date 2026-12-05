@echo off
rem Davi 8.0.0 Bis: Hope 7.0.0 + tree reuse: keeps the MCTS tree between searches (setoption reuse), MSVC x64 /O2 /MD.
rem Output: engine\build\Davi_bis.exe. Set LIBTORCH to override the LibTorch root.
setlocal
if "%LIBTORCH%"=="" set "LIBTORCH=C:\Users\rafae\CLionProjects\santorini2025\extern\libtorch"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
cl /nologo /std:c++20 /O2 /MD /EHsc /DNOMINMAX /DNDEBUG /permissive- /bigobj /W0 ^
  /I"%LIBTORCH%\include" /I"%LIBTORCH%\include\torch\csrc\api\include" ^
  src\main.cpp src\board.cpp src\moves.cpp /Fo:build\ /Fe:build\Davi_bis.exe ^
  /link /INCLUDE:?warp_size@cuda@at@@YAHXZ /LIBPATH:"%LIBTORCH%\lib" torch.lib torch_cpu.lib c10.lib torch_cuda.lib c10_cuda.lib
if errorlevel 1 exit /b 1
if not defined DAVI_GLUB_MODEL set "DAVI_GLUB_MODEL=..\data\glub-61-run\artifacts\glub-6.1.0\santorini_evaluator.pt"
if exist "%DAVI_GLUB_MODEL%" (
    copy /y "%DAVI_GLUB_MODEL%" build\santorini_evaluator.pt >nul
    if errorlevel 1 exit /b 1
)
exit /b 0
