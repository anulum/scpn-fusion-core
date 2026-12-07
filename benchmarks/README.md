# Benchmarks

This directory contains tools for reproducing and collecting benchmark results.

## Quick Start

```bash
# Run all benchmarks and save results with hardware metadata
./benchmarks/collect_results.sh
```

This will:

1. Record your hardware specs (CPU, RAM, OS, toolchain versions)
2. Run all Criterion benchmarks (`cargo bench`)
3. Copy raw Criterion JSON output
4. Run Python kernel profiling
5. Save everything to `benchmarks/results/<timestamp>/`

## What Gets Collected

| File | Contents |
| ------ | ---------- |
| `hardware.txt` | CPU model, core count, RAM, OS, Rust/Python versions |
| `cargo_bench_raw.jsonl` | Raw cargo bench output in JSON lines format |
| `criterion_data/` | Full Criterion statistical analysis (mean, median, CI, plots) |
| `kernel_solve.prof` | Python cProfile binary (loadable with `snakeviz`) |
| `kernel_solve.txt` | Top-N hotspots from cProfile |

## Nonlinear GK Benchmark

`PYTHONPATH=src python benchmarks/gk_solver_comparison.py` runs the current
native nonlinear gyrokinetic APIs on a compact fixed grid and writes:

| File | Contents |
| --- | --- |
| `validation/reports/gk_nonlinear_solver_comparison.json` | NumPy/JAX Krook and Sugama timing plus transport diagnostics |
| `validation/reports/gk_nonlinear_solver_comparison.md` | Human-readable benchmark table and Sugama moment residuals |

Adiabatic-electron benchmark cases keep the historical `chi_e = 0.5 * chi_i`
diagnostic convention. Kinetic-electron cases compute `chi_e` from the
electron distribution moment, so sign and magnitude are species-resolved rather
than inferred from the ion heat flux.

## Polyglot Grad-Shafranov Benchmark

`PYTHONPATH=src python benchmarks/polyglot_gs_solver_comparison.py` runs the
shared fixed-boundary Grad-Shafranov Picard/Jacobi case through the native
Python reference plus native Julia, Go, Rust, and Lean solver packages. Each
non-Python path implements the stencil, nonlinear source construction, Picard
loop, and boundary handling in its own language; these paths are not Python FFI
wrappers.

The polyglot packages also expose native Grad-Shafranov operator-current
diagnostics where applicable: `Delta*psi`, `J_phi = -Delta*psi/(mu0 R)`, and
the integrated toroidal current. Julia, Go, Rust, and Lean implement this
operator in their own language surfaces; package tests exercise manufactured
`psi(R, Z) = c Z^2` closure for Julia, Go, and Rust, while Lean is covered by
the package build surface.

| File | Contents |
| ------ | ---------- |
| `validation/polyglot/gs_picard_reference.toml` | Shared cross-language case definition |
| `validation/reports/polyglot_gs_solver_comparison.json` | Hardware metadata, solver timings, and parity metrics |
| `validation/reports/polyglot_gs_solver_comparison.md` | Human-readable timing and parity report |

The local CLI benchmark includes process start-up and compilation-cache checks
for language CLI paths. Use long-lived processes or cloud GPU/CPU runners for
throughput comparisons.

## Transport Rust/PyO3 and NumPy Comparison

Build the Python extension in release mode, then run the fixed cylindrical
transport comparison:

```bash
maturin develop --release --manifest-path scpn-fusion-rs/crates/fusion-python/Cargo.toml
.venv/bin/python benchmarks/bench_transport_polyglot.py
```

The benchmark applies identical `float64` inputs and accuracy gates to the
canonical NumPy path and the Rust solver exposed through PyO3. Its timed scope
includes backend construction, input transfer, ten public solver steps, and
final-profile readback. The checked-in local result records one cold sample,
31 paired warm samples per backend, software and build versions, host load,
CPU affinity, governor state, and the complete numerical-parity result.

| File | Contents |
| ------ | ---------- |
| `POLYGLOT_PERFORMANCE_CONTRACT.md` | Required correctness, timing, provenance, and disclosure fields for promoted polyglot backends |
| `validation/reports/transport_polyglot_comparison.json` | Machine-readable raw samples, environment metadata, and gate result |
| `validation/reports/transport_polyglot_comparison.md` | Human-readable side-by-side timing and correctness table |

The measured timing ratio describes the disclosed loaded workstation and is
not a portable performance guarantee. Re-run the same command to measure the
comparison on another machine.

## Transport JAX and NumPy Comparison

Run the reconciled ten-step cylindrical transport rollout through JAX/XLA and
the canonical NumPy implementation:

```bash
.venv/bin/python benchmarks/bench_transport_jax.py
```

The JAX path uses one compiled `lax.scan` rollout. The timed boundary includes
array construction, host/device transfers, ten CN steps, synchronization, and
final readback. The report also compares the JAX source gradient with a central
finite-difference replay through the NumPy path.

| File | Contents |
| --- | --- |
| `validation/reports/transport_jax_comparison.json` | Raw paired samples, JAX device metadata, parity, analytic accuracy, and gradient evidence |
| `validation/reports/transport_jax_comparison.md` | Human-readable JAX/NumPy timing and correctness table |

The automatic runtime uses the retained per-kernel ordering rather than
assuming an accelerator is faster. Use `backend="jax"` on
`simulate_transport_scenario` to request the reconciled JAX provider without a
silent fallback.

## Rust Multigrid Scaling Validation

`python validation/benchmark_rust_multigrid_scaling.py` runs the native Rust
geometric multigrid V-cycle on 33x33, 65x65, and 129x129 fixed-boundary
Grad-Shafranov grids. The report records residual history, contraction, cycles,
and single-run local timings.

| File | Contents |
| --- | --- |
| `validation/reports/rust_multigrid_scaling.json` | Machine-readable convergence/scaling evidence and environment metadata |
| `validation/reports/rust_multigrid_scaling.md` | Human-readable convergence/scaling report |

This validation is not an isolated release-performance claim. Use Criterion or
dedicated pinned-core runners before citing multigrid speedups.

## Dispatcher Kernel-Tier Benchmark

`PYTHONPATH=src python benchmarks/bench_dispatcher_kernel_tiers.py` runs the
five canonical A2 dispatcher kernels through `core/_multi_compat.py` and writes:

| File | Contents |
| --- | --- |
| `validation/reports/dispatcher_kernel_tiers_benchmark.json` | Selected tier, local timing row, output checksum, NumPy-floor proof, and `fallback_telemetry_validation` for each dispatch kernel |

The timing rows are local non-isolated regression evidence. The accepted
contract is the tier proof: every kernel keeps Rust and NumPy registered, every
kernel resolves through the dispatcher, and forced Rust unavailability records
one `multi_backend` fallback telemetry event per kernel while selecting NumPy.

## Criterion Benchmarks

Three benchmark suites are defined in the Rust workspace:

| Suite | Crate | What It Measures |
| ------- | ------- | ------------------ |
| `sor_bench` | fusion-math | SOR step at 65x65 and 128x128, Chebyshev vs fixed |
| `inverse_bench` | fusion-core | Full LM reconstruction (FD vs analytical Jacobian) |
| `picard_bench` | fusion-core | Full-order Grad-Shafranov Picard/SOR and Picard/multigrid solves |
| `vacuum_bench` | fusion-core | Full-order vacuum-field solve from ITER-like PF coil set |
| `neural_transport_bench` | fusion-ml | MLP inference single-point and 50-point batch |

## Latest Local Rust Equilibrium Numbers

Measured on 2026-05-24 with `cargo bench` on the local workstation:
Intel Core i5-11600K (6C/12T), 31.1 GB RAM, Linux 6.17.0-29-generic,
Rust 1.95.0, Python 3.12.3, NVIDIA GTX 1060 6GB present for JAX/CUDA
comparisons. Rust benches used the release profile with fat LTO.

| Benchmark | Scope | Criterion centre estimate |
| ----------- | ------- | --------------------------- |
| `picard_gs_solve/sor_33x33` | Full-order Grad-Shafranov SOR, 33x33 grid, 10 Picard iterations | 412.83 us |
| `picard_multigrid_solve/multigrid_33x33` | Full-order Grad-Shafranov Picard multigrid, 33x33 grid, 10 Picard iterations | 844.59 us |
| `vacuum_field_33x33_6coils` | Vacuum field from six ITER-like coils, 33x33 grid | 139.55 us |
| `vacuum_field_65x65_6coils` | Vacuum field from six ITER-like coils, 65x65 grid | 488.86 us |

These are full-order Rust equilibrium component timings. They are separate
from the reduced-order Rust flight-simulator kernel measured by
`validation/verify_10khz_rust.py`. The 33x33 multigrid Criterion result is
slower than the SOR result on this local low-grid case, so it must not be cited
as a speedup claim.

## Comparing Results

Criterion stores historical results in `target/criterion/`. After running
benchmarks on different hardware or after code changes, Criterion automatically
reports percentage changes vs the previous run.

For cross-machine comparison, save the `benchmarks/results/<timestamp>/`
directories and compare the `hardware.txt` + Criterion estimates.

## Reference Numbers

See [`docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) for the reference timing
tables and hardware environment description.
