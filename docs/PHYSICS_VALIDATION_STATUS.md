# Physics Validation Status

## Purpose and reading order

This status sheet captures current physics-validation posture. Use it to identify what is accepted, what is blocked, and where additional evidence is still required.

> Last reconciled: 2026-07-28 against the tracked manufactured-source,
> strict-backend, and public-example FreeGS artifacts. These are distinct lanes
> and must not be promoted across evidence boundaries.

## 1. FreeGS Parity

### Current State

Tracked FreeGS evidence is split into three distinct lanes. The first two are
modes of `validation/benchmark_vs_freegs.py`; the public-example reconstruction
is a separate, narrower benchmark:

| Mode | Gate | Status |
| ------ | ------ | -------- |
| Solov'ev analytic reference | psi_nrmse < 0.11 + all cases converged | **PASS** (`unconverged_case_count=0`) |
| FreeGS strict, five synthetic cases | psi_nrmse < 0.005 + 5 more gates | **FAIL** (`unconverged_case_count=5`, last tracked manual run) |
| FreeGS public-example same-case reconstruction | 7 fail-closed thresholds + 3-resolution convergence | **Accepted local evidence** (2 cases; not accepted full-fidelity) |

Latest manufactured-source artifact (`artifacts/freegs_benchmark.json`,
2026-05-25):

| Case | Psi NRMSE | q NRMSE | Axis Err (m) | Sep NRMSE | Converged |
| ------ | ----------- | --------- | -------------- | ----------- | ----------- |
| ITER-like | 0.000 | 0.000 | 0.000 | 0.000 | Yes |
| SPARC-like | 0.000 | 0.000 | 0.000 | 0.000 | Yes |
| Spherical-tokamak | 0.000 | 0.676 | 0.000 | 0.000 | Yes |
| KSTAR-like | 0.000 | 0.000 | 0.000 | 0.000 | Yes |
| SPARC-high-kappa | 0.000 | 0.000 | 0.000 | 0.000 | Yes |

### FreeGS Strict Thresholds (6 conjunctive gates)

- `psi_nrmse < 0.005` (22x tighter than Solov'ev)
- `psi_nrmse_normalized < 0.06`
- `q_nrmse < 0.10`
- `axis_error_m < 0.10`
- `separatrix_nrmse < 0.05`
- `flux_area_rel_error < 0.12`

### Root Cause of Gap

Solov'ev lane compares against an analytic solution (self-referential: analytic BC +
analytic source). FreeGS lane compares against an iterative nonlinear solver solving the
full GS equation with pressure/current profiles — a fundamentally different problem class.

The manufactured-source lane now reports zero psi error by construction and is
not evidence for strict FreeGS parity. The last tracked five-case strict run
(`validation/reports/freegs_strict_backend_benchmark.json`, 2026-05-25) had
FreeGS available but produced no finite comparison scores: two cases failed
O-point discovery and three failed Picard convergence. It therefore remains a
fail-closed strict result, not a numeric threshold comparison.

The newer public-example reconstruction report accepts two local same-case
comparisons with three-resolution convergence. Its artifact explicitly marks
both cases `accepted_full_fidelity=false`; it does not supersede the failed
five-case strict lane or close external full-fidelity validation.

### Known Issues

1. FreeGS strict workflow is manual-dispatch only (`.github/workflows/freegs-strict.yml`).
2. Normalization is correct (scale-invariant NRMSE), but the two lanes compare different
   problems — Solov'ev is a manufactured solution, FreeGS is a free-boundary solve.
3. The convergence-required Solov'ev aggregate gate is enforced, but the last
   tracked strict run failed at solver runtime before finite metrics were available.
4. The accepted public-example lane is local, two-case evidence and explicitly
   not accepted full-fidelity evidence.

### Roadmap Actions

- Resolve the five-case strict O-point/Picard failures before calibrating numeric thresholds.
- Keep the Solov'ev lane convergence-required in CI/artifact checks; reject any future
  case with `our_converged=false` even if `psi_nrmse` is below threshold.
- Re-run the manual strict lane with current pinned dependencies after the runtime
  failures are understood; do not substitute the manufactured or two-case lanes.
- The strict EFIT/GEQDSK benchmark gate now exists in
  `validation/psi_pointwise_rmse.py`. The bundled 18-file report is
  intentionally failing against the 5% target (`pass_count=0/18`,
  `mean_psi_rmse_norm=2.289`, `worst_psi_rmse_norm=10.627`) and attributes all
  rows to profile-source mismatch while the operator-source manufactured solve
  remains near machine precision.

### Key Files

| File | Purpose |
| ------ | --------- |
| `validation/benchmark_vs_freegs.py` | Manufactured-source and five-case strict benchmark driver |
| `tests/test_freegs_benchmark.py` | Core benchmark contract tests |
| `tests/test_freegs_benchmark_enhanced.py` | Enhanced benchmark tests |
| `tools/check_freegs_strict_artifact.py` | Strict artifact validator |
| `.github/workflows/freegs-strict.yml` | Manual-dispatch strict lane |
| `artifacts/freegs_benchmark.json` | Latest results (Solov'ev mode) |
| `validation/reports/freegs_strict_backend_benchmark.json` | Last tracked five-case strict result (fail-closed runtime failures) |
| `validation/reports/freegs_public_example_reconstruction.json` | Two-case local same-case and grid-convergence report (v1); the strict-parity classifier treats it as legacy, non-admitting evidence |
| `validation/validate_grad_shafranov_solovev.py` | Solov'ev exact-equilibrium suite: operator truncation, SOR, and dispatched multigrid all converge at second order to the analytic field (`validation/reports/grad_shafranov_solovev.json`) |
| [`docs/PSI_GATE_ATTRIBUTION.md`](PSI_GATE_ATTRIBUTION.md) | Per-file attribution of the intentionally failing 18-file ψ_N reconstruction gate (generated, drift-checked) |

---

## 2. Transport / ITPA Validation

### Current State: ALL GATES PASS

| Metric | Value | Threshold | Status |
| -------- | ------- | ----------- | -------- |
| Shots validated | 53 | — | — |
| Machines | 20 | — | — |
| tau_E RMSE | 0.097 s | — | — |
| Relative RMSE | 37.4% | — | — |
| Within 2-sigma | 72% | >= 70% | PASS |
| Abs relative error p95 | 2.162 | <= 2.50 | PASS |
| Z-score p95 | 3.792 | <= 4.00 | PASS |

### IPB98(y,2) Implementation

Source: `src/scpn_fusion/core/scaling_laws.py`

Coefficients (ITER Physics Basis, NF 39 2175, 1999; reprinted in Verdoolaege
et al., NF 61 076006, 2021, Table 7, p. 18):

- C=0.0562, alpha_Ip=0.93, alpha_BT=0.15, alpha_n=0.41, alpha_P=-0.69,
  alpha_R=1.97, alpha_kappa=0.78, alpha_eps=0.58, alpha_M=0.19

Fit data range (DB2.8 ELMy H-mode, 1 310 entries from 9 tokamaks; Verdoolaege
et al. 2021, Table 2, p. 7 and Table 1, p. 6): Ip 0.17-5.1 MA, BT 0.94-5.8 T,
ne 1.2-43 x10^19 m^-3, P_loss 0.39-21 MW, R 0.67-3.4 m, kappa_a 0.93-2.5,
eps 0.16-0.41, M 1.0-2.0 AMU. `assess_ipb98y2_domain` reports this as
`in_db28_fit_data_range`.

Declared validity envelope (repository choice, not a published range; reported
as `in_training_domain`): Ip 0.4-22 MA, BT 0.3-14 T, ne 0.5-25 x10^19 m^-3,
P_loss 0.5-220 MW, R 0.45-8.5 m, kappa 1.0-3.0, eps 0.08-0.9, M 1.0-3.0 AMU.
ITER lies inside the envelope but outside the fit data range; SPARC-class
high-field inputs exceed the fit data range in Ip, BT, P_loss and M.

### Curated H-mode Dataset

- 53 shots across 24 machines (ITER, JET, DIII-D, ASDEX-U, C-Mod, JT-60U,
  NSTX, MAST, KSTAR, EAST, SPARC, ARC, and 12 others).
- Source: `validation/reference_data/itpa/hmode_confinement.csv`
- Provenance: each row cites its own paper in the `source` column; ITER, ARC and
  SPARC rows are design points, not measurements.

### Gyro-Bohm Calibration

- c_gB = 2.58 +/- 2.19 (fitted to the bundled 53-shot subset).
- Transport model: gyro-Bohm + Chang-Hinton neoclassical.
- RMSE: 0.27 s (59.8% relative) — higher uncertainty than IPB98 fit.

### Known Gaps

1. The 53-row table is illustrative. The ITPA DB5.2.3 database holds 14 153
   records from 19 tokamaks (Verdoolaege et al. 2021, p. 4).
2. SPARC BT=12.2 T is about twice the DB2.8 fit data maximum (5.8 T); ITER and
   SPARC predictions are extrapolations of the fit.
3. IPB98 is purely empirical — no separation of neoclassical/anomalous transport.
4. No explicit pedestal structure treatment (parabolic profile assumption).
5. Gyro-Bohm model shows much higher uncertainty than IPB98 scaling.

### Roadmap Actions

- Expand to 100+ shots / 30+ machines (v4.0 goal per ROADMAP.md).
- Pending: CFS data release for additional SPARC shots.
- Pending: GA access for DIII-D raw MDSplus data.
- Pending: EUROfusion access for JET DT campaign shots.

### Key Files

| File | Purpose |
| ------ | --------- |
| `validation/validate_transport_itpa.py` | Standalone ITPA validation |
| `validation/validate_real_shots.py` | Three-lane validation (eq, transport, disruption) |
| `validation/benchmark_transport_uncertainty_envelope.py` | Contract benchmark |
| `validation/reports/transport_uncertainty_envelope_benchmark.json` | Latest results |
| `validation/reference_data/itpa/hmode_confinement.csv` | 53-shot dataset |
| `validation/reference_data/itpa/ipb98y2_coefficients.json` | Scaling law coefficients |
| `src/scpn_fusion/core/scaling_laws.py` | IPB98(y,2) implementation |

---

## 3. Neural Equilibrium Surrogate

### Architecture

PCA (20 components) + MLP (12 -> 128 -> 64 -> 32 -> 20), pure NumPy.

Input: 12D feature vector (Ip, Bt, R_axis, Z_axis, pprime_scale, ffprime_scale,
simag, sibry, kappa, delta_upper, delta_lower, q95).

Output: 129x129 poloidal flux psi(R,Z) grid.

### Training Data

- The 8 SPARC files under `validation/reference_data/sparc`: three `.geqdsk`
  and five `.eqdsk` files, brought to one 129x129 grid.
- 25 perturbed profiles per file.
- The shape of the boundary does not enter the training. `kappa`, `delta_upper`
  and `delta_lower` are the constants 1.7, 0.3 and 0.3 in every sample, while the
  boundaries of the files give 1.08 to 1.95, -0.06 to 0.34 and -0.06 to 0.55.
  The weights carry no information about these inputs, so pass the constants to
  `predict`.

### Current Accuracy

Measured on 28 December 2026 with `validation/benchmark_sparc_geqdsk_rmse.py`, on
the unperturbed files of the training. No independent file is held out.

| Metric | Value |
| -------- | ------- |
| NRMSE (best, `lmode_vv`) | 4.9e-4 |
| NRMSE (worst, `sparc_1300`) | 1.6e-2 |
| Gate threshold | 0.05 (5%) |
| SPARC cases | PASS (8/8) |
| With the shapes of the files as input, worst NRMSE | 2.9e-2 |

The table held 3.1e-5 to 1.03e-4 until that day. Those numbers belong to earlier
weights from three files, which the weights of 9 March 2026 replaced.

### SOR Solver Fix (This Session)

`validation/psi_pointwise_rmse.py`: replaced hardcoded `omega=1.3, max_iter=200`
with optimal SOR omega `2/(1 + sin(pi/N))` and `max_iter=5000`.

All 8 SPARC files now converge (480-540 iters, res ~5e-9).
High NRMSE (0.4-1.5) remains in the manufactured-source solve — root cause is
reference data GS residuals (2.5-65.7), not solver error.

### Weight File

`weights/neural_equilibrium_sparc.npz` (2.9 MB, 2026-03-09).
Format: `np.savez(allow_pickle=False)` with PCA + MLP weights.
Does NOT depend on UPDE Kuramoto coupling (unaffected by prior bug fixes).

`weights/neural_equilibrium_iter_v1.npz` is tracked as a standard ITER 6.2 m
surrogate artifact with
`validation/reports/iter_surrogate_weight_validation.json`. Runtime code exposes
`iter_surrogate_artifact_status()` so consumers can distinguish this loadable
standard artifact from the still-open high-fidelity GPU retraining campaign.

### Known Gaps

1. Only 8 files, without an independent test case.
2. All training data is SPARC — no other machine. Elongation and triangularity
   are not learned.
3. No uncertainty quantification (point estimates only).
4. GS residual loss is approximate penalty, not exact autodiff.
5. Fixed 129x129 grid resolution.

### Roadmap Actions

- Expand to 50-200 GEQDSK files across multiple machines and regimes.
- Add H-mode equilibria, DIII-D, JET, KSTAR data when available.
- Consider larger MLP (256, 128, 64) for larger datasets.
- Add MC dropout or Bayesian variant for uncertainty.
- GPU retraining estimated at 5-15 min for 10K samples.

### Key Files

| File | Purpose |
| ------ | --------- |
| `src/scpn_fusion/core/neural_equilibrium.py` | Architecture + train/predict |
| `src/scpn_fusion/core/neural_equilibrium_training.py` | Training entrypoint |
| `src/scpn_fusion/core/neural_equilibrium_kernel.py` | FusionKernel drop-in replacement |
| `validation/benchmark_sparc_geqdsk_rmse.py` | Benchmark script |
| `validation/psi_pointwise_rmse.py` | Point-wise psi(R,Z) validation and strict EFIT/GEQDSK aggregate gate |
| `validation/reports/psi_efit_nrmse_benchmark.json` | Latest strict 18-file EFIT/GEQDSK gate report |
| `weights/neural_equilibrium_sparc.npz` | Pretrained weights |
| `weights/pretrained_surrogates_manifest.json` | Training metadata |
| `artifacts/sparc_geqdsk_rmse_benchmark.json` | Latest benchmark results |

---

## 4. GPU Training Infrastructure

### Available Training Pipelines

| Model | Script | Framework | Data Source | GPU Time | Status |
| ------- | -------- | ----------- | ------------- | ---------- | -------- |
| Neural Transport (QLKNN) | `tools/train_neural_transport_qlknn.py` | JAX | Zenodo QLKNN-10D (500K-sample subset drawn here) | 1-2 h | Production |
| FNO Spatial | `tools/train_fno_qlknn_spatial.py` | JAX | QLKNN oracle (200 equilibria) | 30-60 min | Production |
| GS-Transport Surrogate | `src/.../gs_transport_surrogate_training.py` | NumPy | TransportSolver (5K samples) | 10-30 min | Production |
| Neural Equilibrium | `src/.../neural_equilibrium_training.py` | NumPy | SPARC GEQDSK (8 files) | 5-15 min | Production |
| Multi-Regime FNO | `src/.../fno_training_multi_regime.py` | NumPy | Synthetic H-W | 30-90 min | Research-only |
| Advanced FNO (velocity) | `src/.../fno_jax_training.py` | JAX | GENE data (not available) | TBD | Scaffold only |

### GPU Requirements

| Resource | Minimum | Recommended |
| ---------- | --------- | ------------- |
| VRAM | 6 GB | 24 GB (RTX A4000/A5000) |
| CUDA | 12.x | 12.4 |
| cuDNN | 9.x | 9.x |
| RAM | 16 GB | 32 GB |
| Storage | 50 GB | 200 GB (includes QLKNN-10D download) |

Install: `pip install -e ".[gpu,ml,dev]"`

### UpCloud GPU Deployment

```bash
# 1. Clone + install
git clone https://github.com/anulum/scpn-fusion-core.git
cd scpn-fusion-core
pip install -e ".[gpu,ml,dev]"

# 2. Verify GPU
python tools/check_gpu.py

# 3. Download data (QLKNN-10D, ~12 GB)
python tools/download_qlknn10d.py
python tools/qlknn10d_to_npz.py --max-samples 500000

# 4. Train neural transport (primary model)
python tools/train_neural_transport_qlknn.py

# 5. Train FNO spatial
python tools/train_fno_qlknn_spatial.py

# 6. Validate
python validation/full_validation_pipeline.py
```

### External Service Workflow

For production FNO retraining on real gyrokinetic data:

1. Export request: `python tools/export_fno_external_retrain_request.py`
2. Service trains on GENE/CGYRO flux-tube runs externally.
3. Import: `python tools/import_external_fno_weights.py --manifest ... --weights ...`
4. Validate: re-run full pipeline.
Runbook: local-only retraining operations log and `validation/task2_pretrained_surrogates_benchmark.py`

### Pretrained Weights Status

| Weight | Date | Accuracy | Depends on Corrected Physics? |
| -------- | ------ | ---------- | ------------------------------- |
| `mlp_itpa` | 2026-02-16 | RMSE 13.5% | No (ITPA scaling fit) |
| `fno_eurofusion_jet` | 2026-02-16 | rel_L2=0.79 | No (retired, non-default) |
| `neural_equilibrium_sparc` | 2026-03-09 | NRMSE ≤1.6e-2 on its training files | No (GS-only, no UPDE) |

All weights generated before the 2026-02-21 physics hardening pass, but none depend
on the corrected subsystems (Kuramoto coupling, MRE disruption, Bosch-Hale reactivity).
The FNO weight is retired from default use (v4.0 decision: retrain on real
gyrokinetic data or remove).

### Priority for GPU Training

1. **Neural Transport (QLKNN)** — most useful, cleanest pipeline, public data.
2. **FNO Spatial** — quick win, JAX-accelerated, improves turbulence modelling.
3. **Neural Equilibrium** — needs more GEQDSK files first (8 files insufficient).
4. **Multi-Regime FNO** — research-only, synthetic data only.

---

## 5. Reference Data Provenance

Source: `validation/reference_data/provenance_manifest.json` (v2, 2026-03-05).

### Real Data (from published sources)

| Dataset | Files | Source |
| --------- | ------- | -------- |
| SPARC equilibria | 5 EQDSK + 3 lmode GEQDSK | CFS/MIT public design data |
| SPARC POPCON | 1 CSV | Published design tables |
| SPARC device description | 1 JSON | Public design parameters |
| H-mode confinement | 53 shots, 1 CSV | Curated rows, each citing its own paper; not drawn from the ITPA database |
| ITPA coefficients | 2 JSON | IPB98(y,2) coefficients (ITER Physics Basis; uncertainties declared) and a repository gyro-Bohm calibration |
| QLKNN-10D benchmarks | 1 JSON (summary) | Values printed in van de Plassche et al. 2020 |
| QLKNN-10D training data | 500K-sample subset drawn here (Zenodo) | QuaLiKiz quasilinear gyrokinetic calculations |

### Synthetic Data (generated in-repo)

| Dataset | Files | Provenance Label |
| --------- | ------- | ------------------ |
| DIII-D equilibria | 5 GEQDSK | `synthetic-v1` ("DIII-D-like") |
| DIII-D disruption shots | 16 NPZ | `synthetic-v1` ("synthetic DIII-D-like") |
| JET equilibria | 5 GEQDSK | `synthetic-v1` ("JET-like") |
| Blind validation suite | 2 JSON | `synthetic-v1` |

### Training Data Summary

| Model | Trains On | Real? |
| ------- | ----------- | ------- |
| Neural Transport (QLKNN) | Zenodo QLKNN-10D (500K-sample subset drawn here) | **Yes** (quasilinear gyrokinetic) |
| Neural Equilibrium | 8 SPARC GEQDSK/EQDSK | **Yes** (real CFS/MIT) |
| MLP ITPA | 53-row curated H-mode CSV | **Partly** (measured rows plus ITER, ARC and SPARC design points) |
| FNO turbulence | Synthetic Hasegawa-Wakatani | **No** (retired, non-default) |
| GS-Transport surrogate | TransportSolver oracle | **No** (synthetic) |
| Disruption predictor | 16 DIII-D-like NPZ | **No** (synthetic) |

### Data Access Blockers

- **DIII-D raw data**: Pending GA MDSplus access (would replace synthetic GEQDSK + disruption shots).
- **JET DT campaign**: Pending EUROfusion data access (would replace synthetic JET GEQDSK).
- **Additional SPARC**: Pending CFS data release (currently 8 equilibria; target 20+).
