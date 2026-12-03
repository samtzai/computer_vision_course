@echo off
REM Windows equivalent of the Makefile
REM Usage: make.bat <target> [arguments]
REM Targets: install, git-config, test, lint, format, check, train-cnn, run-cnn, figures

if "%1"=="" goto help
if "%1"=="help" goto help
if "%1"=="install" goto install
if "%1"=="git-config" goto git-config
if "%1"=="test" goto test
if "%1"=="lint" goto lint
if "%1"=="format" goto format
if "%1"=="check" goto check
if "%1"=="train-cnn" goto train-cnn
if "%1"=="run-cnn" goto run-cnn
if "%1"=="figures" goto figures

echo Error: unknown target "%1"
echo Run "make.bat" without arguments to see the available targets
goto :eof

:help
echo Available targets:
echo   install     - Install the environment (uv sync)
echo   git-config  - Configure git: make.bat git-config "Your Name" "you@email.com"
echo   test        - Run the tests (pytest, no windows)
echo   lint        - Lint the code with ruff
echo   format      - Format the code with ruff
echo   check       - lint + format check + tests
echo   train-cnn   - Practice 8: train the CNN (optional: make.bat train-cnn 2)
echo   run-cnn     - Practice 8: predict with the trained CNN
echo   figures     - Regenerate the code-generated figures in docs\figures
goto :eof

:install
uv sync
echo.
echo ------------------ PROJECT READY -----------------------
echo Activate the environment: .\.venv\Scripts\Activate.ps1  (PowerShell)  or  .venv\Scripts\activate.bat  (cmd)
echo List the exercises: uv run python -m src.exercise_02.t01_basic_operations --list
echo.
goto :eof

:git-config
if "%~2"=="" goto git-config-usage
if "%~3"=="" goto git-config-usage
git config --global user.name "%~2"
git config --global user.email "%~3"
git config --global pull.rebase false
git config --global pull.ff false
echo.
echo ------------------ GIT CONFIGURED ----------------------
echo user.name:  %~2
echo user.email: %~3
echo pull: merge (no rebase, no fast-forward)
echo.
goto :eof

:git-config-usage
echo Error: git-config needs your name and your email
echo Usage: make.bat git-config "Your Name" "you@email.com"
goto :eof

:test
set MPLBACKEND=Agg
uv run pytest
goto :eof

:lint
uv run ruff check src tests docs
goto :eof

:format
uv run ruff format src tests docs
goto :eof

:check
uv run ruff check src tests docs || goto :eof
uv run ruff format --check src tests docs || goto :eof
set MPLBACKEND=Agg
uv run pytest
goto :eof

:train-cnn
if "%~2"=="" (
    uv run python -m src.exercise_08.t01_train_CNN
) else (
    uv run python -m src.exercise_08.t01_train_CNN --epochs %~2
)
goto :eof

:run-cnn
uv run python -m src.exercise_08.t02_run_CNN
goto :eof

:figures
uv run python docs/figures/make_figures.py
goto :eof
