@echo off
setlocal EnableDelayedExpansion

REM ============================================================
REM 2. CHECK PYTHON ENVIRONMENT
REM ============================================================

echo.
echo [2/8] Checking Python environment...

python --version

if errorlevel 1 goto :ERROR

python -c "import setuptools, Cython, PyInstaller"

if errorlevel 1 (
    echo [ERROR] Missing Python build dependencies.
    echo.
    echo Install them using:
    echo python -m pip install setuptools wheel Cython PyInstaller
    goto :ERROR
)

echo [OK] Python build environment available.

echo ---------------------------------------
echo Cleaning old builds ...
echo ---------------------------------------

if exist dist (
    rmdir /s /q dist
)

if exist build (
    rmdir /s /q build
)

if exist dist (
    echo ERROR: Could not remove dist directory.
    echo Please close any running application instances.
    pause
    exit /b 1
)

del /Q *.c *.pyd 2>nul

echo ---------------------------------------
echo Upgrading build dependencies ...
echo ---------------------------------------
python -m pip install --upgrade pip setuptools wheel cython

echo ---------------------------------------
echo Running Cython build (static linking) ...
echo ---------------------------------------
python setup.py clean --all
python setup.py build_ext --inplace

echo ---------------------------------------
echo Searching for generated .pyd files ...
echo ---------------------------------------
set pyd_files=
for %%f in (*.pyd) do (
    set pyd_files=!pyd_files! %%f
)

echo Found: !pyd_files!

if "!pyd_files!"=="" (
    echo ERROR: No .pyd files were generated!
    echo Setup.py probably didn't detect your .pyx sources.
    exit /b 1
)

echo ---------------------------------------
echo Moving .pyd files into dist folder ...
echo ---------------------------------------
mkdir dist
for %%f in (!pyd_files!) do (
    move %%f dist >nul
)

echo ---------------------------------------
echo Running PyInstaller ...
echo ---------------------------------------
pyinstaller beck-view-digitize.spec --noconfirm

echo ---------------------------------------
echo Copy final EXE back to project root ...
echo ---------------------------------------
copy /y dist\beck-view-digitize-bundle\beck-view-digitize.exe "%CD%" >nul

echo.
echo #############################################################
echo   Static EXE build complete - NO DLLs required at runtime!
echo #############################################################
echo.
