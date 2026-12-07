<!--
SCPN Fusion Core — 3D Gap Audit and Phase 2 Reset
© 1998–2026 Miroslav Šotek. All rights reserved.
Contact: www.anulum.li | protoscience@anulum.li
ORCID: https://orcid.org/0009-0009-3560-0851
License: GNU AGPL v3 | Commercial licensing available
-->

# 3D Gap Audit and Phase 2 Trajectory Reset

## Context and placement

This page is the operational gap log for the 3D trajectory lane. It records each gap, risk signal, and closure path so execution sequencing remains consistent between planner, code updates, and benchmark gates.

Date of restructuring: 2026-02-13

This document replaces the flat queue with a gated plan so delivery remains progressive and non-regressive.

## Usage in daily engineering

The document is used as the single source of execution order for 3D-related work
in the public-facing lane. Contributors should consult the track map before coding,
run the corresponding validation command for the lane they touch, and only
advance to the next track when the current lane gate is explicitly complete in
validation reports.

## Trajectory Assessment

Current trajectory is positive but at risk of scope collision.

- Positive: core Phase 1 3D baseline landed (`G3D-01`, `G3D-02`, `G3D-03`, `G3D-04`, `G3D-06`, `G3D-08`).
- Positive: CI includes dedicated 3D OBJ smoke and RMSE artifact checks.
- Risk: queue mixed executable tasks with research-grade tasks in one lane.
- Risk: several requested target paths do not exist in the repository, which breaks execution sequencing.
- Risk: external-data-heavy tasks (TORAX, large gyrokinetic datasets, ADAS tables) were not gated by data/licensing readiness.

Conclusion: direction is correct, but work must be split into gated tracks with readiness criteria.

## Baseline 3D Gap Status

| Gap ID | Status | Current State | Required Extension |
| --- | --- | --- | --- |
| G3D-01 | Done | Reduced VMEC-like flux-coordinate interface in `src/scpn_fusion/core/equilibrium_3d.py` | Evolve toward full 3D force-balance closure in later phase |
| G3D-02 | Done | Reduced 3D field-line and Poincare diagnostics in `src/scpn_fusion/core/fieldline_3d.py` | Evolve toward self-consistent 3D field solve |
| G3D-03 | Done | Reduced low-order toroidal closure in `scpn-fusion-rs/crates/fusion-core/src/transport.rs` | Evolve to full `(rho, theta, phi)` resolved transport |
| G3D-04 | Done | Reduced toroidal-harmonic closure in `scpn-fusion-rs/crates/fusion-physics/src/fno.rs` | Evolve to native 3D spectral tensor evolution |
| G3D-05 | Done | Reduced 3D volumetric blanket surrogate added in `src/scpn_fusion/nuclear/blanket_neutronics.py` and `scpn-fusion-rs/crates/fusion-nuclear/src/neutronics.rs` | Evolve toward higher-fidelity mesh-driven neutronics in later phase |
| G3D-06 | Done | Reduced 3D strike-point asymmetry projection in `scpn-fusion-rs/crates/fusion-nuclear/src/divertor.rs` | Evolve toward full 3D SOL/target coupling |
| G3D-07 | Done | Toroidal asymmetry observables added in `src/scpn_fusion/core/fieldline_3d.py`, consumed in disruption paths `src/scpn_fusion/control/disruption_predictor.py` and `scpn-fusion-rs/crates/fusion-ml/src/disruption.rs` | Evolve toward richer mode-resolved instability signatures in later phase |
| G3D-08 | Done | CI includes 3D smoke and RMSE artifact checks | Keep green as a hard regression gate |

## Conflict Normalization (Path and Scope)

The following requested tasks are retained, but normalized to actual repository paths before execution.

| Requested Path (non-existent) | Normalized Target Path(s) |
| --- | --- |
| `scpn/neuro_symbolic_compiler.py` | `src/scpn_fusion/scpn/compiler.py`, `src/scpn_fusion/scpn/controller.py` |
| `control/disruption_predictor.rs` | `scpn-fusion-rs/crates/fusion-ml/src/disruption.rs`, `src/scpn_fusion/control/disruption_predictor.py` |
| `transport/toroidal_closure.rs` | `scpn-fusion-rs/crates/fusion-core/src/transport.rs`, `scpn-fusion-rs/crates/fusion-physics/src/turbulence.rs` |
| `engineering/divertor.py` | `src/scpn_fusion/core/divertor_thermal_sim.py`, `scpn-fusion-rs/crates/fusion-nuclear/src/divertor.rs` |
| `modes/fueling.py` | `src/scpn_fusion/control/spi_mitigation.py` (extend with fueling mode) or new module under `src/scpn_fusion/control/` |

## Phase 3 Imported-Pack Path Normalization

The following high-impact instruction packs have been normalized to existing repository paths.

| Imported Pack | Canonical Path Mapping |
| --- | --- |
| Control + simulation enhancement pack | `src/scpn_fusion/control/neural_surrogate_mpc.py`, `src/scpn_fusion/control/neuro_cybernetic_controller.py`, `src/scpn_fusion/control/spi_mitigation.py`, `src/scpn_fusion/control/tokamak_digital_twin.py`, `src/scpn_fusion/control/tokamak_flight_sim.py`, `src/scpn_fusion/control/advanced_soc_fusion_learning.py`, `src/scpn_fusion/control/analytic_solver.py`, `src/scpn_fusion/control/director_interface.py`, `src/scpn_fusion/control/disruption_predictor.py`, `src/scpn_fusion/control/fusion_control_room.py`, `src/scpn_fusion/control/fusion_optimal_control.py` |
| HPC solver enhancement pack | `src/scpn_fusion/hpc/types.h`, `src/scpn_fusion/hpc/solver.cpp`, `src/scpn_fusion/hpc/hpc_bridge.py`, `tests/test_hpc_bridge.py` |
| Nuclear enhancement pack | `src/scpn_fusion/nuclear/blanket_neutronics.py`, `src/scpn_fusion/nuclear/nuclear_wall_interaction.py`, `src/scpn_fusion/nuclear/pwi_erosion.py`, `src/scpn_fusion/nuclear/temhd_peltier.py`, `src/scpn_fusion/nuclear/__init__.py`, `tests/test_blanket_neutronics.py`, `tests/test_pwi_erosion.py`, `tests/test_temhd_peltier.py` |
| SCPN compiler enhancement pack | `src/scpn_fusion/scpn/structure.py`, `src/scpn_fusion/scpn/compiler.py`, `src/scpn_fusion/scpn/contracts.py`, `src/scpn_fusion/scpn/controller.py`, `src/scpn_fusion/scpn/artifact.py`, `tests/test_controller.py`, `tests/test_snn_rl_tearing_mode_fault_benchmark.py`, `validation/snn_rl_tearing_mode_fault_benchmark.py` |

Notes:

- Source instruction documents under `src/scpn_fusion/*/Enhancement Plan*.md` are local coordination inputs and are not mirrored to GitHub.
- Execution queue authority remains local coordination notes under `.coordination/` and is not mirrored in public-facing docs.

## Restructured Phase 2 Tracks

### Track A: Stability and Regression Guard (mandatory)

- Keep `cargo clippy --all-targets --all-features -- -D warnings` green.
- Keep 3D smoke (`examples/run_3d_flux_quickstart.py`) green in CI.
- No Track B/C work merges without passing Track A gates.

### Track B: Close Remaining Baseline 3D Gaps

- B1: Deliver `G3D-05` reduced 3D volumetric blanket surrogate.
- B2: Deliver `G3D-07` toroidal asymmetry observables and control feature wiring.

### Track C: Control Realism and Resilience (incremental)

- C1: Add bounded fault/noise campaign harness on existing control/disruption path.
- C2: Add delay/noise primitives in `digital_twin.rs` and latency-aware interfaces in `mpc.rs`.

### Track D: Advanced Research (incubation only until gates are met)

- Includes the GyroSwin-like turbulence surrogate benchmark, the TORAX-hybrid
  realtime control benchmark, the HEAT-ML magnetic-shadow design-scanner
  benchmark, the SNN/RL tearing-mode fault benchmark, the ice-pellet density-
  control validation, the synthetic disruption anomaly-alarm campaign (default
  threshold gate not met), the
  compact-reactor engineering-constraint
  validation, the liquid-metal TEMHD divertor validation, the stellarator SNN
  stability-control validation, the NSTX-U/SPARC digital-twin
  ingestion campaign, the deterministic CPU/GPU-sim runtime benchmark, the
  EU-DEMO/K-DEMO synthetic holdout validation, the control-resilience campaign, the release-readiness gate,
  and the six reduced-physics RFCs under `docs/rfc/`.
- Each item requires an RFC with:
  - data source and license confirmation,
  - benchmark protocol,
  - target path mapping to existing modules,
  - explicit contingency path if an external dependency is unavailable.

## Reclassified Queue State

- Ready now (execution lane): none.
- Delivered in current sprint: control-resilience baseline via `validation/control_resilience_campaign.py` and control-path hooks in Python/Rust modules.
- Needs RFC before coding: none.
- Delivered advanced v1 lanes (synthetic scope): the GyroSwin-like turbulence
  surrogate benchmark, the TORAX-hybrid realtime control benchmark, the
  HEAT-ML magnetic-shadow design-scanner benchmark, the SNN/RL tearing-mode
  fault benchmark, the ice-pellet density-control validation, the synthetic
  disruption anomaly-alarm campaign (default threshold gate not met), the
  compact-reactor engineering-constraint validation, the liquid-metal TEMHD
  divertor validation, the stellarator SNN stability-control validation, the
  NSTX-U/SPARC digital-twin ingestion campaign, the
  deterministic CPU/GPU-sim runtime benchmark, the EU-DEMO/K-DEMO synthetic
  holdout validation, the control-resilience campaign, the release-readiness gate, and the six reduced-physics RFCs under `docs/rfc/`.
- Blocked by external dependency readiness: tasks requiring TORAX fork sync, large external gyrokinetic datasets, or ADAS data ingestion.

## Next Sprint Queue

Execution queue is defined in local `.coordination/` operational notes.
Advanced-task RFC tracking is maintained in local coordination notes and is not mirrored in public docs.

Only items in that queue are considered in-sprint active work.

## Phase 2 Exit Criteria

- Baseline reduced 3D gaps `G3D-01..G3D-08` complete with tests.
- CI remains green for Python + Rust + 3D smoke.
- Resilience campaign harness and thresholded report path merged (`validation/control_resilience_campaign.py`).
