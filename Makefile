.PHONY: help install git-config test lint format check train-cnn run-cnn figures

GIT_NAME ?=
GIT_EMAIL ?=
EPOCHS ?= 10

help:
	@echo "Available targets:"
	@echo "  install     - Install the environment (uv sync)"
	@echo "  git-config  - Configure git: make git-config GIT_NAME=\"Your Name\" GIT_EMAIL=\"you@email.com\""
	@echo "  test        - Run the tests (pytest, no windows)"
	@echo "  lint        - Lint the code with ruff"
	@echo "  format      - Format the code with ruff"
	@echo "  check       - lint + format check + tests"
	@echo "  train-cnn   - Practice 8: train the CNN (EPOCHS=$(EPOCHS))"
	@echo "  run-cnn     - Practice 8: predict with the trained CNN"
	@echo "  figures     - Regenerate the code-generated figures in docs/figures"

install:
	@uv sync
	@echo
	@echo ------------------ PROJECT READY -----------------------
	@echo "Activate the environment: source .venv/bin/activate"
	@echo "List the exercises: uv run python -m src.exercise_02.t01_basic_operations --list"
	@echo

git-config:
	@if [ -z "$(GIT_NAME)" ] || [ -z "$(GIT_EMAIL)" ]; then \
		echo "Usage: make git-config GIT_NAME=\"Your Name\" GIT_EMAIL=\"you@email.com\""; \
		exit 1; \
	fi
	@git config --global user.name "$(GIT_NAME)"
	@git config --global user.email "$(GIT_EMAIL)"
	@git config --global pull.rebase false
	@git config --global pull.ff false
	@echo
	@echo ------------------ GIT CONFIGURED ----------------------
	@echo "user.name:  $(GIT_NAME)"
	@echo "user.email: $(GIT_EMAIL)"
	@echo "pull: merge (no rebase, no fast-forward)"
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
