@echo off
setlocal EnableExtensions
title Volt Electronics Support
cd /d "%~dp0"
echo.
echo   Volt Electronics Support - Consumer Electronics RAG chatbot
echo   ===========================================================
echo.

rem ---- 1. Find Python 3.11 or newer --------------------------------------------
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY goto :have_python
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto :have_python
echo   Python 3.11 or newer was not found on this computer.
echo   1. Install it from https://www.python.org/downloads/
echo   2. In the installer, tick "Add python.exe to PATH".
echo   3. Double-click START_HERE.bat again.
echo.
pause
exit /b 1

:have_python
rem ---- 2. Virtual environment and packages --------------------------------------
if not exist ".venv\Scripts\python.exe" goto :make_venv
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto :have_venv
echo   The existing .venv uses an old Python version; rebuilding it...
rmdir /s /q ".venv"
:make_venv
echo   First start: creating the virtual environment...
%PY% -m venv .venv
if errorlevel 1 goto :fail_venv

:have_venv
set "VPY=.venv\Scripts\python.exe"
"%VPY%" scripts\deps_ok.py >nul 2>nul
if not errorlevel 1 (
  echo   Packages already installed - starting.
  goto :start_app
)
echo   Installing packages. The first start downloads about 400 MB (3-8 minutes); later starts skip this step.
"%VPY%" -m pip install --disable-pip-version-check --quiet --upgrade pip >nul 2>nul
"%VPY%" -m pip install --disable-pip-version-check --progress-bar on -r requirements.txt
if errorlevel 1 goto :fail_pip
"%VPY%" -m pip install --disable-pip-version-check --progress-bar on -r requirements-vector.txt
if errorlevel 1 (
  echo.
  echo   Note: the vector-search packages ^(fastembed, faiss-cpu^) could not be installed.
  echo   The app still works using TF-IDF retrieval. Check your internet connection and start again to retry.
  echo.
) else (
  "%VPY%" scripts\deps_ok.py --mark >nul 2>nul
)

:start_app
if not exist ".env" copy ".env.example" ".env" >nul

rem ---- 3. Start the app and open the browser --------------------------------------
"%VPY%" scripts\start_app.py
echo.
echo   The app has stopped.
pause
exit /b 0

:fail_venv
echo.
echo   Could not create the virtual environment in this folder.
echo   Move the project to a folder you can write to, such as Documents, and try again.
echo.
pause
exit /b 1

:fail_pip
echo.
echo   Installing the packages failed. Check your internet connection and try again.
echo   If it keeps failing, delete the .venv folder and double-click START_HERE.bat again.
echo.
pause
exit /b 1
