@echo off
rem run.bat -- double-click to run the AD drug-combination solvers on Windows.
rem
rem   run.bat                   a menu: the whole test pipeline (P), compare scalar vs
rem                             AVX2, real data, benchmark, tests, rebuild. Offers the
rem                             first-time setup if needed.
rem   run.bat --pipeline        the whole pipeline without the menu: build, tests, real
rem   run.bat --pipeline full   data, agreement, reference answers, speed with the
rem                             proposal's timing method, time to answer, peak memory,
rem                             GPU counters and a report (docs\modules\evaluation.md).
rem                             "quick" (the default) takes a few minutes. Exits with 1
rem                             if a stage failed. As Administrator it also runs
rem                             Nsight Compute.
rem   run.bat <main.py options> passes the options straight to python\main.py, e.g.
rem       run.bat --synthetic 1000 --platforms scalar avx2 --k 5 --t0 2.0 --t1 0.02
rem
rem   run.bat --skip-cudaq ... skips the CUDA-Q (nvq++) check; same as AD_SKIP_CUDAQ=1.
rem
rem CUDA-Q (platform "qaoa") has no native Windows build: it is installed and built inside
rem WSL 2 -- see docs\setup\cuda-q.md. Rebuilding here checks WSL for nvq++ and stops if
rem it is missing, unless the check is skipped.
rem
rem First-time setup (done for you when missing) needs Python 3.11+ with the "py"
rem launcher, Visual Studio with C++ and CMake, NASM for the AVX2 module and, for
rem platforms "cuda", "cuda_v2" and "exact_cuda", the CUDA Toolkit (nvcc) and an NVIDIA GPU.
setlocal
cd /d "%~dp0"
set "PY=%CD%\.venv\Scripts\python.exe"

rem Strip --skip-cudaq and --pipeline [quick|full] from the arguments; the rest go to
rem python\main.py.
set "ARGS="
set "PIPELINE_MODE="
set "FROM_COMMAND_LINE="
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--pipeline" goto :parse_pipeline
if /i "%~1"=="--skip-cudaq" (set "AD_SKIP_CUDAQ=1") else set ARGS=%ARGS% %1
shift
goto :parse_args
:parse_pipeline
set "PIPELINE_MODE=quick"
set "FROM_COMMAND_LINE=1"
shift
if /i "%~1"=="full" set "PIPELINE_MODE=full"
if /i "%~1"=="full" shift
if /i "%~1"=="quick" shift
goto :parse_args
:args_done

if not exist "%PY%" goto :offer_setup
if defined PIPELINE_MODE goto :run_pipeline
if not exist "python\module_2_avx*.pyd" goto :offer_build
if defined ARGS goto :pass_through

:menu
cls
echo AD drug-combination solver
echo.
echo   P  Run the whole test pipeline, start to finish: C, AVX2 and CUDA  (start here)
echo.
echo   1  Compare scalar vs AVX2 (and CUDA v1/v2, if built) on a random problem
echo   2  Run on the real Alzheimer's data (downloads it the first time)
echo   3  Speed benchmark tables
echo   4  Run all tests
echo   5  Rebuild (after changing C, assembly or CUDA code)
echo   Q  Quit
echo.
set "CHOICE="
set /p "CHOICE=Choose P, 1-5 or Q: "
if /i "%CHOICE%"=="P" goto :pipeline
if /i "%CHOICE%"=="1" goto :synthetic
if /i "%CHOICE%"=="2" goto :real_data
if /i "%CHOICE%"=="3" goto :benchmark
if /i "%CHOICE%"=="4" goto :tests
if /i "%CHOICE%"=="5" goto :rebuild
if /i "%CHOICE%"=="Q" exit /b 0
goto :menu

:synthetic
set "N=512"
set "K=5"
echo.
set /p "N=Number of drugs [512]: "
set /p "K=Drugs to pick [5]: "
if exist "python\module_4_cuda*.pyd" goto :synthetic_cuda
echo.
"%PY%" python\main.py --synthetic %N% --platforms scalar avx2 --k %K% --t0 2.0 --t1 0.02
goto :done

:synthetic_cuda
rem The GPU runs every chain at once, so give it many; each CPU runs them one by one.
set "CHAINS=1024"
set /p "CHAINS=Chains [1024]: "
echo.
"%PY%" python\main.py --synthetic %N% --platforms scalar avx2 cuda cuda_v2 --k %K% --chains %CHAINS% --sweeps 200 --t0 2.0 --t1 0.02
goto :done

:real_data
echo.
"%PY%" python\main.py --platforms exact_cpu scalar avx2 --k 2 --t0 2.0 --t1 0.02
goto :done

:benchmark
if not exist "build\Release\sa_bench.exe" goto :offer_build
echo.
build\Release\sa_bench.exe --quick
if not exist "build\Release\sa_cuda_bench.exe" goto :done
echo.
build\Release\sa_cuda_bench.exe --quick
goto :done

:tests
echo.
call :find_cmake
if not defined CMAKE_BIN echo CMake not found: skipping the C tests.
if defined CMAKE_BIN "%CMAKE_BIN%ctest.exe" --test-dir build -C Release
"%PY%" -m pytest tests -q -p no:cacheprovider
goto :done

:rebuild
echo.
call :check_cudaq || goto :done
call :find_cmake
if not defined CMAKE_BIN goto :no_cmake
call :build || goto :failed
echo.
echo Built, and the modules are copied into python\.
goto :done

:pipeline
echo.
echo The whole pipeline: build, unit tests, the real AD data, cross-platform agreement,
echo reference answers, exact search, speed (2 warm-ups + 10 runs, median and spread),
echo time to answer, peak memory, GPU hardware counters, and one report.
echo.
echo   1  Quick: 128 and 512 drugs, picking 3, 5 and 8. A few minutes.
echo   2  Full: the proposal's sizes, 128 to 2048 drugs. About an hour or more.
echo.
set "PICK=1"
set /p "PICK=Choose 1 or 2 [1]: "
set "PIPELINE_MODE=quick"
if "%PICK%"=="2" set "PIPELINE_MODE=full"

:run_pipeline
echo.
echo Close other programs now, so the timings are clean.
echo.
echo === Building (only what changed) ===
call :find_cmake
if not defined CMAKE_BIN goto :no_cmake
call :build || goto :failed
rem Fresh Nsight Compute counters need Administrator rights; "net session" succeeds only
rem with them.
set "NSIGHT="
net session >nul 2>&1 && set "NSIGHT=--nsight"
"%PY%" python\evaluate.py --mode %PIPELINE_MODE% --ctest "%CMAKE_BIN%ctest.exe" %NSIGHT%
set "RESULT=%ERRORLEVEL%"
echo.
echo The latest %PIPELINE_MODE% report: data\evaluation\latest-%PIPELINE_MODE%.md
if defined FROM_COMMAND_LINE exit /b %RESULT%
set "PIPELINE_MODE="
goto :done

:build
rem Configures and builds build\ and copies the Python modules into python\. Needs
rem CMAKE_BIN; fails with errorlevel 1.
call :select_generator
"%CMAKE_BIN%cmake.exe" -S . -B build %GENERATOR% -DAD_BUILD_PYTHON=ON -DPython_EXECUTABLE="%PY%" || exit /b 1
"%CMAKE_BIN%cmake.exe" --build build --config Release || exit /b 1
copy /y build\Release\*.pyd python\ >nul || exit /b 1
exit /b 0

:pass_through
"%PY%" python\main.py%ARGS%
exit /b %ERRORLEVEL%

:offer_setup
echo The Python environment (.venv) is not set up yet.
set "ANSWER=Y"
set /p "ANSWER=Set it up now? This downloads Python packages [Y/n]: "
if /i not "%ANSWER%"=="Y" exit /b 1
where py >nul 2>nul || goto :no_python
echo.
py -3 -m venv .venv || goto :failed
rem The last four are pyproject.toml's "viz" group, which tests\test_visualize.py needs.
"%PY%" -m pip install numpy pandas requests networkx pytest pybind11 matplotlib plotly scipy "fonttools>=4.50,<4.69" || goto :failed
goto :rebuild

:offer_build
echo The solvers are not built yet.
set "ANSWER=Y"
set /p "ANSWER=Build them now? [Y/n]: "
if /i not "%ANSWER%"=="Y" exit /b 1
goto :rebuild

:check_cudaq
rem Fails (errorlevel 1) when nvq++ is not installed in WSL, unless AD_SKIP_CUDAQ=1.
if "%AD_SKIP_CUDAQ%"=="1" (
  echo Skipping the CUDA-Q check; platform "qaoa" will be unavailable.
  exit /b 0
)
where wsl >nul 2>nul || goto :no_cudaq
wsl -e bash -c "command -v nvq++ >/dev/null || test -x /opt/nvidia/cudaq/bin/nvq++" >nul 2>nul || goto :no_cudaq
echo CUDA-Q found in WSL. Build the "qaoa" module from WSL with scripts/build_native.sh.
exit /b 0
:no_cudaq
echo CUDA-Q (nvq++) was not found in WSL; it is needed for platform "qaoa".
echo Install it with docs\setup\cuda-q.md, or skip this check:
echo   run.bat --skip-cudaq     or     set AD_SKIP_CUDAQ=1
exit /b 1

:select_generator
rem With a CUDA compiler, build with Ninja inside the Visual Studio environment: CMake's
rem Visual Studio generator only finds CUDA when CUDA's VS integration is installed.
rem "Ninja Multi-Config" writes to build\Release\ just like the VS generator does.
set "GENERATOR="
set "WANT_GENERATOR=Visual Studio"
call :find_cuda_toolchain
if defined VCVARS (
  set "GENERATOR=-G "Ninja Multi-Config" -DCMAKE_MAKE_PROGRAM="%NINJA%""
  set "WANT_GENERATOR=Ninja Multi-Config"
  set "VSCMD_START_DIR=%CD%"
  rem "<nul": vcvars must not read from run.bat's own input.
  if not defined VSCMD_VER call "%VCVARS%" <nul >nul
)
rem CMake refuses to switch generators in place: clear the old configuration.
if not exist build\CMakeCache.txt exit /b 0
findstr /c:"CMAKE_GENERATOR:INTERNAL=%WANT_GENERATOR%" build\CMakeCache.txt >nul && exit /b 0
echo Reconfiguring build\ for the "%WANT_GENERATOR%" generator.
del /q build\CMakeCache.txt
if exist build\CMakeFiles rmdir /s /q build\CMakeFiles
exit /b 0

:find_cuda_toolchain
rem Sets VCVARS and NINJA when nvcc and Visual Studio's x64 environment are both present.
set "VCVARS="
set "NINJA="
where nvcc >nul 2>nul || if not exist "%CUDA_PATH%\bin\nvcc.exe" exit /b 0
set "VSINSTALLER=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
if not exist "%VSINSTALLER%\vswhere.exe" exit /b 0
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSINSTALLER%\vswhere.exe" -latest -property installationPath`) do set "VSDIR=%%i"
if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" exit /b 0
if not exist "%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" exit /b 0
set "VCVARS=%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"
set "NINJA=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
rem vcvars64.bat calls vswhere.exe by name.
set "PATH=%PATH%;%VSINSTALLER%"
exit /b 0

:find_cmake
rem Sets CMAKE_BIN to the folder holding cmake.exe and ctest.exe (with a trailing \):
rem CMake on PATH first, else the copy that ships with Visual Studio.
set "CMAKE_BIN="
for /f "delims=" %%i in ('where cmake 2^>nul') do if not defined CMAKE_BIN set "CMAKE_BIN=%%~dpi"
if defined CMAKE_BIN exit /b 0
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 0
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSDIR=%%i"
set "VSCMAKE=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\"
if exist "%VSCMAKE%cmake.exe" set "CMAKE_BIN=%VSCMAKE%"
exit /b 0

:no_python
echo The Python launcher "py" was not found. Install Python 3.11 or newer from
echo https://www.python.org/downloads/ and run this again.
goto :done_then_exit

:no_cmake
echo CMake was not found. Install Visual Studio with "Desktop development with C++"
echo (it includes CMake), and NASM from https://www.nasm.us for the AVX2 module.
if defined FROM_COMMAND_LINE exit /b 1
goto :done

:failed
echo.
echo Something above failed.
if defined FROM_COMMAND_LINE exit /b 1
goto :done

:done
echo.
pause
if not exist "%PY%" exit /b 1
if not exist "python\module_2_avx*.pyd" exit /b 1
goto :menu

:done_then_exit
echo.
pause
exit /b 1
