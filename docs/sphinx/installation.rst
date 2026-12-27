============
Installation
============

SCPN-Fusion-Core supports three installation paths: a pure-Python core install
(fastest to get started), an optional Rust-accelerated install, and a
Docker-based install. Native performance is kernel-, input-, build-, and
hardware-specific; use the linked benchmark reports instead of a generic
speedup multiplier.

Requirements
------------

- Python 3.11 or later
- NumPy >= 2.4, < 3
- SciPy >= 1.10, < 2

Optional runtime stacks are exposed via extras:

- ``[ui]``: Streamlit dashboard
- ``[ml]``: JAX/JAXLIB ML lanes
- ``[rl]``: Gymnasium RL environments
- ``[studio]``: Studio federation (Python 3.11 or later; Platform >= 0.11.3.dev0, < 0.12)
- ``[full]``: all optional runtime stacks + physics extras

From PyPI (Recommended)
-----------------------

Pre-built wheels include the Python core package::

    pip install scpn-fusion

Install optional stacks explicitly as needed::

    pip install "scpn-fusion[ui]"
    pip install "scpn-fusion[ml]"
    pip install "scpn-fusion[rl]"
    pip install "scpn-fusion[full]"

The ``[studio]`` extra currently requires the exact canonical Platform source
because published SDK 0.11.2 predates the v2 contract. Follow the source and
hash-locked installation recipe in :doc:`userguide/studio_federation` before
installing this extra.

From Source (Pure Python)
-------------------------

Clone the repository and install in editable mode::

    git clone https://github.com/anulum/scpn-fusion-core.git
    cd scpn-fusion-core
    pip install -e .

This installs the pure-Python package.  Every module auto-detects the
Rust extension at import time and falls back to NumPy/SciPy if it is not
available.  You will see a one-time info message at import::

    INFO: scpn_fusion_rs not found -- using NumPy fallback.

Development Install
-------------------

For running the test suite and the linters::

    pip install -e ".[dev]"
    pytest tests/ -v

The ``[dev]`` extra installs test/type-check tooling only.  The documentation
tools are in ``requirements/docs.txt``, a lock for Python 3.13.

Pinned Review Install
---------------------

For release review, external reproduction, or onboarding where dependency drift
must be minimized, use the hash-pinned lock files under ``requirements/`` before
installing the editable source tree.  The Python 3.12 minimal path is::

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install --require-hashes -r requirements/minimal.txt
    python -m pip install --no-deps -e .

Use ``requirements/docs.txt`` for documentation-only work and
``requirements/ci-py312.txt`` for CI-equivalent Python 3.12 review.  These files
are generated from ``requirements/*.in`` by ``tools/regenerate-requirements.sh``
with hashes enabled; edit the ``.in`` files first, then regenerate the locked
``.txt`` outputs.

Rust Kernel Build (Optional)
-----------------------------

The ``scpn-fusion-rs/`` directory contains a 13-crate Rust workspace that
mirrors the Python package structure. Building it enables selected native
equilibrium, control, transport, phase, GPU, and polyglot kernels. It does not
make every Python path native, and backend availability alone is not benchmark
evidence.

Prerequisites:

- Rust 1.94 or later (``rustup`` recommended; in a checkout it takes the release
  that ``rust-toolchain.toml`` names)
- ``maturin`` (``pip install maturin``)

Build steps::

    cd scpn-fusion-rs

    # Build the native library
    cargo build --release

    # Run Rust tests
    cargo test --all-features

    # Build Python bindings (produces scpn_fusion_rs.pyd / .so)
    cd crates/fusion-python
    maturin develop --release

After building, restart Python and the package will auto-detect the Rust
extension::

    >>> from scpn_fusion.core import RUST_BACKEND
    >>> print(RUST_BACKEND)
    True

``RUST_BACKEND`` confirms dispatch availability only. For measured values,
follow ``docs/BENCHMARKS.md``, ``RESULTS.md``, and the referenced JSON/Markdown
artifacts; compare only equivalent workloads and hardware metadata.

Rust Benchmarks
^^^^^^^^^^^^^^^

Criterion micro-benchmarks are included for the SOR stencil, inverse
solver, and neural transport MLP::

    cd scpn-fusion-rs
    cargo bench

Docker
------

The repository describes a Docker image of the dashboard. The hosted tests build
and start it on every change (``tools/check_container.sh``)::

    # Run the Streamlit dashboard at http://localhost:8501
    docker compose up --build

    # Or build and run manually
    docker build -t scpn-fusion-core .
    docker run -p 8501:8501 scpn-fusion-core

    # With the test tools; the tests come from the mounted checkout
    docker build --build-arg INSTALL_DEV=1 -t scpn-fusion-core:dev .
    docker run --rm -v "$PWD:/app:ro" scpn-fusion-core:dev \
        python -m pytest -p no:cacheprovider tests/test_container_image.py

The image includes the Python package, the shipped weights and the compiled
Rust extension. The weights that only training uses stay out of it.

Verifying the Installation
--------------------------

After installation, verify that the package loads correctly::

    python -c "import scpn_fusion; print(scpn_fusion.__version__)"

Run a quick equilibrium solve to confirm numerical correctness::

    scpn-fusion kernel

Expected output: a converged Grad-Shafranov equilibrium with magnetic
axis position, safety factor profile, and plasma current reported to
stdout.
