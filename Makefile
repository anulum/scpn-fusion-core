# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Fusion Core — source/config header compliance
.PHONY: test lint fmt changelog docs docs-build docs-api-python docs-api-rust docs-api-go docs-api-julia docs-api-cpp docs-api-lean docs-serve bench clean build preflight bandit sast install-hooks

PYTHON ?= python
SPHINXBUILD ?= sphinx-build
DOCS_SOURCE ?= docs/sphinx
DOCS_BUILD ?= docs/sphinx/_build/html

test:
	pytest tests/ -v --cov=scpn_fusion --cov-report=term

test-rust:
	cd scpn-fusion-rs && cargo test

test-all: test test-rust

lint:
	ruff check src/ tests/

fmt:
	ruff format src/ tests/
	ruff check --fix src/ tests/
	cd scpn-fusion-rs && cargo fmt

bandit:
	bandit -r src/scpn_fusion/ -c pyproject.toml -q

sast: bandit

preflight:
	python tools/run_python_preflight.py

preflight-fast:
	python tools/run_python_preflight.py --no-tests

# the change fragments as the next release will show them; the tool is in requirements/docs.txt
changelog:
	towncrier build --draft --version check

docs:
	$(MAKE) docs-build

docs-api-python:
	$(PYTHON) tools/run_native_docs.py --language python

docs-api-rust:
	$(PYTHON) tools/run_native_docs.py --language rust

docs-api-go:
	$(PYTHON) tools/run_native_docs.py --language go

docs-api-julia:
	$(PYTHON) tools/run_native_docs.py --language julia

docs-api-cpp:
	$(PYTHON) tools/run_native_docs.py --language cpp

docs-api-lean:
	$(PYTHON) tools/run_native_docs.py --language lean

docs-build: docs-api-python docs-api-rust docs-api-go docs-api-julia docs-api-cpp docs-api-lean
	PYTHONPATH=src $(SPHINXBUILD) -W -b html $(DOCS_SOURCE) $(DOCS_BUILD)

docs-serve: docs-build
	$(PYTHON) -m http.server --directory $(DOCS_BUILD) 8000

bench:
	python validation/full_validation_pipeline.py

build:
	python -m build

install-hooks:
	git config core.hooksPath .githooks
	@echo "Git hooks installed (.githooks/pre-push)"

clean:
	rm -rf dist/ build/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	cd scpn-fusion-rs && cargo clean
