@echo off
setlocal
cd /d "%~dp0"
if defined VIDEO_REVIEW_PYTHON goto run
if exist ".local\runtime\python.exe" set "VIDEO_REVIEW_PYTHON=.local\runtime\python.exe"
if defined VIDEO_REVIEW_PYTHON goto run
if exist ".venv\Scripts\python.exe" set "VIDEO_REVIEW_PYTHON=.venv\Scripts\python.exe"
if not defined VIDEO_REVIEW_PYTHON set "VIDEO_REVIEW_PYTHON=python"
:run
"%VIDEO_REVIEW_PYTHON%" -B run_review.py --open
if errorlevel 1 pause
