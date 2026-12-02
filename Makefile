# All targets are thin wrappers over the CLI so they also work without `make`
# (e.g. on Windows: `uv run ragnostic demo offline`).
.PHONY: test lint demo-offline demo-models demo-llm clean

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

demo-offline:
	uv run ragnostic demo offline

demo-models:
	uv run --extra models ragnostic demo models

demo-llm:
	uv run --extra llm ragnostic demo llm

clean:
	uv run ragnostic cache clear
