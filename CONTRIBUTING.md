# Contributing to SCPN Fusion Core

Contributions from plasma physics, scientific computing and software engineering
are welcome. This guide says how to set up the project, what a change must hold,
and how it reaches `main`.

Everyone who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report
a vulnerability privately as [SECURITY.md](SECURITY.md) describes, never in a
public issue. For questions use
[GitHub Discussions](https://github.com/anulum/scpn-fusion-core/discussions).

## Set up

The package supports Python 3.11 to 3.14; the hosted tests run on 3.11, 3.12 and 3.14,
the documentation is built on 3.13. JAX 0.7, which the extra `ml` needs, has no build
for Python 3.15.

```bash
git clone https://github.com/<your-username>/scpn-fusion-core.git
cd scpn-fusion-core
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements/ci-py312.txt
python -m pip install --no-deps -e .
pre-commit install
```

`requirements/ci-py311.txt` and `requirements/ci-py314.txt` are the same lock for the
other two versions. Weights and
reference arrays are stored with Git LFS:

```bash
git lfs install
git lfs pull
python tools/check_lfs_hygiene.py
```

The development container in `.devcontainer/` holds the same environment. The
`Dockerfile` builds the image that runs the dashboard; `bash tools/check_container.sh`
builds and starts it as the hosted check does.

### Rust

The package works without Rust: the dispatched kernels then use NumPy and SciPy. For
work on the native kernels install Rust with [rustup](https://rustup.rs/). The crates
need Rust 1.94 or newer. `rust-toolchain.toml` names the release that builds and checks
them here and in the hosted jobs; rustup installs it at the first call of Cargo.

```bash
cd scpn-fusion-rs
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

`maturin develop --release` in `scpn-fusion-rs/crates/fusion-python` builds the
Python bindings.

## What a change must hold

- **One purpose.** One fix, one feature or one refactoring, with its tests and its
  documentation.
- **Tests through the public interface.** A new function has tests for its normal
  use, its limits and its errors. A fix has a test that fails without it. A
  physics module is held to a conservation law, a symmetry or a known solution.
  Tests run the real code; they do not replace parts of it.
- **Types and documentation.** `mypy` runs in strict mode and every public Python
  object has a NumPy-style docstring. Every public Rust item has a `///` comment,
  and library code returns `FusionResult<T>` instead of calling `unwrap()`.
- **No silenced checks.** Repair a finding; do not add a suppression for it.
- **Evidence for claims.** A number in the documentation names the file or the run
  that it comes from.
- **Ownership header.** Every new source file starts with the header below, in the
  comment style of its language, followed by one line that says what the file is. A
  file that you create or change carries the present year as its last one.
- **Plain British English** in documentation, comments and messages.

```python
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
```

## Check a change

Run the tests that your change affects, and the static checks:

```bash
pytest tests/test_<module>.py
pre-commit run --all-files
python tools/run_python_preflight.py --no-tests
```

The whole test suite is large and runs on the hosted runners, so nobody has to
finish it locally. `python tools/run_python_preflight.py --gate release` runs the
complete release gate on your machine if you want it.

If a check reports drift or a stale manifest, regenerate the file with the tool
that the message names and commit the result.

### The sharded test suite

The hosted checks split the Python suite into four shards for each interpreter
with `tools/ci_test_shards.py`. Each shard derives the same partition from the
test modules and the timing snapshot `tools/ci_test_timings.json`. Timings order
the modules and never add or remove one; a new module enters by itself.

The union job passes when every shard succeeded, the shards together ran every
collected test exactly once, and the combined coverage meets
`tools/coverage_guard_thresholds.json`. To run one shard:

```bash
python tools/ci_test_shards.py run --lane 3.12 --shard 2/4 \
  --timings tools/ci_test_timings.json --out-dir /path/to/shard-2 -- -q
```

The union job uploads the next timing snapshot as the artifact `ci-test-timings`.
Commit it to `tools/ci_test_timings.json` when the shards drift out of balance.

## Commit messages

```text
fix(inverse): keep the Jacobian regular when coil currents vanish

The Levenberg-Marquardt step divided by zero near zero coil current.
A Tikhonov floor of 1e-8 bounds the condition number.

Refs: #42
```

The first line follows [Conventional Commits](https://www.conventionalcommits.org/)
with one of the types `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`,
`refactor`, `release`, `revert`, `style` or `test`. The body says why the change is
needed. The maintainers end their own messages with two further lines; a
contributor does not need them.

Never skip a hook with `--no-verify`. If a hook is wrong, say so in the pull
request.

## Pull requests

1. Open an issue first for a new feature or a change of the public interface.
2. Work in a fork, on a branch from the current `main`.
3. Open the pull request with a title that says what changes and a text that says
   why, and link the issue or the paper.
4. Every hosted check must pass. A maintainer reviews the change and lands it;
   [GOVERNANCE.md](GOVERNANCE.md) describes the decision.

Keep personal notes, logs and generated output out of the commit.

## Where things are

| Path | Contents |
| --- | --- |
| `src/scpn_fusion/` | The Python package and primary interface |
| `scpn-fusion-rs/` | Rust workspace with the native kernels and bindings |
| `scpn-fusion-go/`, `scpn-fusion-jl/`, `scpn-fusion-lean/` | Go, Julia and Lean parts |
| `tests/`, `integration_tests/`, `fuzz/` | Test suites |
| `validation/` | Validation runs and reference data |
| `tools/` | Checks and generators that the workflows run |
| `docs/` | Documentation and its Sphinx sources |

[ARCHITECTURE.md](ARCHITECTURE.md) describes the subsystems and how they depend on
one another.

## Licence of contributions

The project is licensed under the GNU Affero General Public License, version 3 or
later. By opening a pull request you state that you may submit the work under this
licence, and you keep the copyright on it. The maintainer offers commercial
licences separately; write to <protoscience@anulum.li>.
