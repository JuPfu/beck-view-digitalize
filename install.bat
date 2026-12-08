@echo off
setlocal EnableDelayedExpansion

REM -----------------------------------------------------------
REM Activate project virtual environment
REM -----------------------------------------------------------

set "VENV_PYTHON=%CD%\venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo ERROR: Project virtual environment not found!
    echo Expected: %VENV_PYTHON%
    goto :error
)

echo Using project virtual environment:
echo %VENV_PYTHON%

"%VENV_PYTHON%" --version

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
"%VENV_PYTHON%" -m pip install --upgrade pip setuptools wheel cython

echo ---------------------------------------
echo Running Cython build (static linking) ...
echo ---------------------------------------
"%VENV_PYTHON%" setup.py clean --all
"%VENV_PYTHON%" setup.py build_ext --inplace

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
