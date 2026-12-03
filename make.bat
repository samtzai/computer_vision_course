@echo off
REM Equivalente en Windows del Makefile
REM Uso: make.bat <objetivo> [argumentos]
REM Objetivos: install, git-config, test, lint, format, check, train-cnn, run-cnn, figures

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

echo Error: objetivo desconocido "%1"
echo Ejecuta "make.bat" sin argumentos para ver los objetivos disponibles
goto :eof

:help
echo Objetivos disponibles:
echo   install     - Instala el entorno (uv sync)
echo   git-config  - Configura git: make.bat git-config "Tu Nombre" "tu@email.com"
echo   test        - Ejecuta los tests (pytest, sin ventanas)
echo   lint        - Revisa el codigo con ruff
echo   format      - Formatea el codigo con ruff
echo   check       - lint + comprobacion de formato + tests
echo   train-cnn   - Practica 8: entrena la CNN (opcional: make.bat train-cnn 2)
echo   run-cnn     - Practica 8: predice con la CNN entrenada
echo   figures     - Regenera las figuras generadas por codigo de docs\figures
goto :eof

:install
uv sync
echo.
echo ------------------ PROYECTO LISTO ----------------------
echo Activa el entorno: .\.venv\Scripts\Activate.ps1  (PowerShell)  o  .venv\Scripts\activate.bat  (cmd)
echo Lista los ejercicios: uv run python -m src.exercise_02.t01_operaciones_basicas --list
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
echo ------------------ GIT CONFIGURADO ---------------------
echo user.name:  %~2
echo user.email: %~3
echo pull: merge (sin rebase ni fast-forward)
echo.
goto :eof

:git-config-usage
echo Error: git-config necesita tu nombre y tu email
echo Uso: make.bat git-config "Tu Nombre" "tu@email.com"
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
