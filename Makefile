.PHONY: help install git-config test lint format check train-cnn run-cnn figures

GIT_NAME ?=
GIT_EMAIL ?=
EPOCHS ?= 10

help:
	@echo "Objetivos disponibles:"
	@echo "  install     - Instala el entorno (uv sync)"
	@echo "  git-config  - Configura git: make git-config GIT_NAME=\"Tu Nombre\" GIT_EMAIL=\"tu@email.com\""
	@echo "  test        - Ejecuta los tests (pytest, sin ventanas)"
	@echo "  lint        - Revisa el código con ruff"
	@echo "  format      - Formatea el código con ruff"
	@echo "  check       - lint + comprobación de formato + tests"
	@echo "  train-cnn   - Práctica 8: entrena la CNN (EPOCHS=$(EPOCHS))"
	@echo "  run-cnn     - Práctica 8: predice con la CNN entrenada"
	@echo "  figures     - Regenera las figuras generadas por código de docs/figures"

install:
	@uv sync
	@echo
	@echo ------------------ PROYECTO LISTO ----------------------
	@echo "Activa el entorno: source .venv/bin/activate"
	@echo "Lista los ejercicios: uv run python -m src.exercise_02.t01_operaciones_basicas --list"
	@echo

git-config:
	@if [ -z "$(GIT_NAME)" ] || [ -z "$(GIT_EMAIL)" ]; then \
		echo "Uso: make git-config GIT_NAME=\"Tu Nombre\" GIT_EMAIL=\"tu@email.com\""; \
		exit 1; \
	fi
	@git config --global user.name "$(GIT_NAME)"
	@git config --global user.email "$(GIT_EMAIL)"
	@git config --global pull.rebase false
	@git config --global pull.ff false
	@echo
	@echo ------------------ GIT CONFIGURADO ---------------------
	@echo "user.name:  $(GIT_NAME)"
	@echo "user.email: $(GIT_EMAIL)"
	@echo "pull: merge (sin rebase ni fast-forward)"
	@echo

test:
	@MPLBACKEND=Agg uv run pytest

lint:
	@uv run ruff check src tests docs

format:
	@uv run ruff format src tests docs

check: lint
	@uv run ruff format --check src tests docs
	@MPLBACKEND=Agg uv run pytest

train-cnn:
	@uv run python -m src.exercise_08.t01_train_CNN --epochs $(EPOCHS)

run-cnn:
	@uv run python -m src.exercise_08.t02_run_CNN

figures:
	@uv run python docs/figures/make_figures.py
