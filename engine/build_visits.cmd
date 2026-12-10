@echo off
rem Davi visits build: Bis 8.0.0 + visit dumps for policy targets (go ... visits), mid-turn
rem roots (position <text> actions ..., positionstate <row state>), visit caps (go maxvisits N),
rem turnactions <move> and turnfromactions <actions>.
rem Output: engine\build\Davi_visits.exe with the Bis 8.0.0 weights beside it.
setlocal
if "%LIBTORCH%"=="" set "LIBTORCH=C:\Users\rafae\CLionProjects\santorini2025\extern\libtorch"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
cl /nologo /std:c++20 /O2 /MD /EHsc /DNOMINMAX /DNDEBUG /permissive- /bigobj /W0 ^
  /I"%LIBTORCH%\include" /I"%LIBTORCH%\include\torch\csrc\api\include" ^
  src\main.cpp src\board.cpp src\moves.cpp /Fo:build\ /Fe:build\Davi_visits.exe ^
  /link /INCLUDE:?warp_size@cuda@at@@YAHXZ /LIBPATH:"%LIBTORCH%\lib" torch.lib torch_cpu.lib c10.lib torch_cuda.lib c10_cuda.lib
if errorlevel 1 exit /b 1
if not defined DAVI_MODEL set "DAVI_MODEL=C:\Users\rafae\PycharmProjects\santoriniMediator\engines\Davi\Bis\8.0.0\santorini_evaluator.pt"
copy /y "%DAVI_MODEL%" build\santorini_evaluator.pt >nul
exit /b %errorlevel%
