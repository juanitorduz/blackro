.PHONY: setup tests prek notebooks docs docs-preview

setup:
	uv sync --extra all

tests:
	uv run pytest -n auto

prek:
	uv run prek run --all-files

# Run every example notebook from top to bottom (MCMC runs again).
notebooks:
	uv run pytest --nbmake docs/examples --no-cov

# Build the documentation site into great-docs/_site/ (the API reference is
# generated from docstrings; notebooks render from their stored outputs, so
# MCMC does not re-run at build time). The per-notebook .qmd wrappers are
# generated on the fly and removed afterward (see scripts/build_docs.py).
# CI passes ARGS=--unversioned for a PR preview.
docs:
	uv run python scripts/build_docs.py build $(ARGS)

# Build and serve the site locally with live reload.
docs-preview:
	uv run python scripts/build_docs.py preview
