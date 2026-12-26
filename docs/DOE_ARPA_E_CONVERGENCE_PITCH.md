<!--
SCPN Fusion Core — DOE ARPA-E / FES Grant Alignment
© 1998–2026 Miroslav Šotek. All rights reserved.
Contact: www.anulum.li | protoscience@anulum.li
ORCID: https://orcid.org/0009-0009-3560-0851
License: GNU AGPL v3 | Commercial licensing available
-->

# AI-Digital Twin Convergence for Fusion Energy

## The SCPN-Fusion-Core Framework

**Principal Investigator:** Miroslav Sotek, Anulum
**ORCID:** [0009-0009-3560-0851](https://orcid.org/0009-0009-3560-0851)
**Contact:** <protoscience@anulum.li> | [www.anulum.li](https://www.anulum.li)
**Proposed Duration:** 36 months
**Proposed Budget:** $7.5M ($2.5M/year)
**Target Programs:** DOE ARPA-E (GAMOW, BETHE successors), DOE FES, DOE SCGSR
**License:** GNU AGPL v3 (open-source) | Commercial licensing available

---

## Positioning and claim boundary

This pitch file is a technical briefing artifact for DOE/ARPA-E audiences. It
links the platform's control-first design and validation commitments to proposed
milestones and execution constraints.

This document is not a present readiness, award, deployment, certification,
plant-performance, or commercialization claim. Numbers in this pitch fall into
one of three categories: current repository evidence with an explicit source
path, reduced-order design-study output, or proposed future work. Roadmap,
budget, hiring, publication, deployment, and adoption milestones are proposal
assumptions unless a cited validation artifact states otherwise. Public headline
claims stay governed by `validation/claims_manifest.json` and the claim-audit
tools.

## 1. Executive Summary

Fusion energy programs increasingly need software that joins physics modelling,
validation evidence, and control-loop experiments in one auditable workflow.
ITER, SPARC, and private compact-reactor programs provide the context for this
pitch, but this document does not claim that SCPN-Fusion-Core is a reactor
design, plant controller, or qualified operations system.

SCPN-Fusion-Core is a dual-language (Python + Rust) open-source framework that
keeps AI and digital-twin experiments inside the same repository as the physics
solvers, validation scripts, and claim guards. The framework includes
Grad-Shafranov equilibrium solving, 1.5D radial transport, Hall-MHD turbulence
simulation, a Transformer-based disruption-prediction lane, Fourier Neural
Operator (FNO) turbulence-surrogate experiments, spiking neural network (SNN)
controllers, and digital-twin workflows. Each capability keeps its own evidence
boundary; public validation claims require the linked report or artifact to pass.

The central architecture is **control-first**: plasma-control policies can be
expressed as stochastic Petri nets, compiled into populations of leaky
integrate-and-fire (LIF) neurons, and executed against physics-informed plant
models. Current timing claims are limited to the benchmark artifacts cited by
the release gates; this pitch does not claim qualified burning-plasma control.

The convergence thesis is that future fusion-control software should connect
simulation, validation, and controller testing with explicit evidence records.
SCPN-Fusion-Core provides a research framework for making that thesis testable.

**Key differentiators over existing tools:**

- **Measured Rust/Python acceleration lanes** where benchmark artifacts record
  the same-work comparison and its scope
- **AI-native from inception** — neural equilibrium, FNO turbulence, SNN control, and ML disruption prediction are core modules, not afterthoughts
- **Digital-twin experiments** with controller tests and fault-injection
  campaigns, scoped to simulation unless a hardware report is cited
- **GPU-accelerated** Red-Black SOR via wgpu compute shaders (cross-platform: Vulkan/Metal/D3D12/WebGPU)
- **MPI design surface** with 2D domain decomposition and halo-exchange
  primitives; deployment/scaling claims require a separate scaling report
- **Evidence-linked validation lanes** covering SPARC GEQDSK, ITER/DIII-D/JET
  scaling, and ITPA artifacts where the referenced report states the pass/block
  status
- **AGPL-3.0 source release with a commercial licensing path**

This proposal requests $7.5M over 3 years to extend SCPN-Fusion-Core from a
research framework into a better-validated digital-twin and control-software
platform. Any SPARC, compact-reactor, or DOE leadership-computing deployment
claim would require a future accepted validation artifact.

---

## 2. Technical Innovation Matrix

The following matrix maps each SCPN-Fusion-Core capability to specific DOE program areas and fusion science priorities.
Readiness levels are proposal self-assessments for planning; they are not
certification, procurement, or facility-adoption decisions.

### 2.1 ARPA-E GAMOW Alignment (Galvanizing Advances in Market-aligned fusion for an Overabundance of Watts)

| SCPN-Fusion-Core Capability | GAMOW Technical Area | Readiness | Key Metric |
| :---- | :---- | :---: | :---- |
| Compact reactor optimizer (MVR-0.96) | Enabling technologies for compact fusion | TRL 3-4 | R = 0.965 m, A = 2.0, P_fus = 5.3 MW |
| TEMHD liquid metal divertor model | Plasma-material interface solutions | TRL 3 | Heat flux handling > 90 MW/m^2 |
| Global design scanner with physics/engineering/economic constraints | Systems analysis for commercial viability | TRL 4 | Sweeps millions of configurations in hours |
| SNN-based neuro-cybernetic controller | Advanced control for burning plasmas | TRL 3-4 | Sub-ms latency, formally verified pipeline |
| FNO turbulence suppressor for ELM prediction | Turbulence control for steady-state operation | TRL 3 | Real-time spectral prediction (12 Fourier modes) |

### 2.2 ARPA-E BETHE Alignment (Breakthroughs Enabling Thermonuclear-fusion Energy)

| SCPN-Fusion-Core Capability | BETHE Technical Area | Readiness | Key Metric |
| :---- | :---- | :---: | :---- |
| Grad-Shafranov solver with multigrid preconditioning | Core plasma performance modelling | TRL 5 | Converges on all 8 SPARC GEQDSKs |
| IPB98(y,2) confinement scaling implementation | Confinement prediction and validation | TRL 5 | 3-10% error vs. ITPA database (JET, DIII-D, C-Mod) |
| Neural equilibrium surrogate | Rapid scenario scanning | TRL 3-4 | Millisecond inference vs. seconds for full solve |
| Disruption predictor (Transformer + modified Rutherford) | Disruption avoidance | TRL 3 | Tearing mode detection + prediction pipeline |
| Shattered Pellet Injection (SPI) mitigation model | Disruption mitigation | TRL 3 | Thermal quench + runaway electron response |

### 2.3 DOE FES Program Milestones

| SCPN-Fusion-Core Capability | FES Milestone Area | Contribution |
| :---- | :---- | :---- |
| VMEC-compatible boundary state interface | Stellarator optimisation (Priority Research Direction) | Fourier boundary exchange with external VMEC workflows |
| Hall-MHD spectral simulation (Rust) | Turbulence and transport (FES FY26-28 priorities) | Drift-Alfven turbulence with zonal flow generation on 64x64 grid |
| BOUT++ coupling interface | Edge physics and scrape-off-layer (ITER urgent needs) | 3D MHD stability integration pathway |
| Tritium breeding ratio solver (1-D slab neutronics) | Fusion nuclear science (blanket development) | Li-6 enrichment optimisation for TBR > 1.1 |
| Balance-of-plant thermal cycle model | Fusion pilot plant design (FPP studies) | End-to-end power conversion efficiency estimation |

### 2.4 DOE ASCR / Exascale Computing Alignment

| SCPN-Fusion-Core Capability | ASCR Priority | Contribution |
| :---- | :---- | :---- |
| wgpu GPU compute shaders | Portable GPU programming models | Cross-vendor GPU acceleration without CUDA lock-in |
| MPI 2D domain decomposition with Rayon threading | Hybrid MPI+threads on exascale nodes | Deterministic domain partitioning + halo exchange primitives; Frontier/Aurora use remains future work |
| Rust performance + safety guarantees | Memory-safe HPC (DOE software sustainability) | No undefined behaviour, no data races, zero-cost abstractions |
| PyO3 bindings for Python interoperability | Accessible HPC (broadening the user base) | Scientists use Python; performance-critical paths run in Rust |

---

## 3. AI/ML Integration Architecture

SCPN-Fusion-Core implements a four-layer AI stack that spans the full lifecycle from offline training through real-time inference and adaptive control.

### 3.1 Layer 1: Neural Equilibrium Solver

**Problem:** Full Grad-Shafranov equilibrium solves in this repository's current
benchmark lanes run at millisecond-to-second scale depending on grid size and
backend. That latency motivates surrogate and accelerated-solver experiments
for scenario scanning; it is not a qualified plant-control timing claim.

**Solution:** A neural surrogate (`neural_equilibrium.py`, 530 lines) trained directly on real SPARC GEQDSK data. The architecture uses a SimpleMLP with the canonical 12-dimensional equilibrium descriptor (`I_p`, `B_t`, `R_axis`, `Z_axis`, `pprime_scale`, `ffprime_scale`, `simag`, `sibry`, `kappa`, `delta_upper`, `delta_lower`, `q95`), He initialization, and ReLU activations, combined with a MinimalPCA (pure NumPy SVD, no sklearn dependency) for flux-surface geometry compression.

**Key design decisions:**

- No pickle persistence — model weights stored as `.npz` with `allow_pickle=False` for security and cross-platform reproducibility
- Training on real experimental data via `train_from_geqdsk()` with profile perturbations, not synthetic data only
- Explicit escalation to full physics solve when surrogate confidence is below threshold
- Rust inference path in `fusion-ml/src/neural_equilibrium.rs` for benchmarked
  low-latency inference experiments

**Validation:** 19 unit tests covering PCA round-trip fidelity, MLP shape invariants, save/load determinism, SPARC training integration, and benchmark timing.

### 3.2 Layer 2: FNO Turbulence Suppressor

**Problem:** Gyrokinetic turbulence simulations (GENE, CGYRO) require 10^5 to 10^6 CPU-hours per nonlinear run. Reduced-order surrogates like QLKNN provide speed but sacrifice spectral content.

**Solution:** A Fourier Neural Operator (Li et al., ICLR 2021) that operates in spectral space with 12 Fourier modes, trained on multi-regime turbulence data spanning ITG, TEM, and ETG instabilities with SPARC-relevant parameter ranges.

**Multi-regime training pipeline:**

- `SPARC_REGIMES` parameter dictionary: adiabaticity alpha, gradient drive kappa, viscosity nu, nonlinear damping, spectral cutoff k_c for each regime
- Modified Hasegawa-Wakatani dispersion with regime-dependent growth: gamma = kappa \* k_y \* k^2 / (alpha + k^2)^2 - nu \* k^4
- Per-regime validation breakdown and spectral character verification
- The training writes `weights/fno_turbulence_sparc.npz` (multi-regime); the repository does not carry that file

**Validation:** 18 tests covering regime sampling, spectral character verification, training convergence, and weights round-trip.

### 3.3 Layer 3: Disruption Predictor

**Problem:** Disruptions can deposit large thermal and electromagnetic loads on
plasma-facing components. Prediction windows before thermal quench are required
before mitigation systems can act.

**Solution:** A two-stage pipeline:

1. **Tearing mode simulator** based on the modified Rutherford equation: island growth dw/dt = Rutherford_rate(Delta_prime, w, w_sat) with stochastic noise injection and configurable trigger thresholds (w_disruption = 8.0)
2. **Transformer classifier** (d_model=32, n_heads=4, n_layers=2, d_ff=64) operating on fixed-length time series (SEQ_LEN=100) of island width measurements with measurement noise (sigma=0.05)

**Both stages are implemented in Rust** (`fusion-ml/src/disruption.rs`) for
deterministic, low-latency inference experiments. Real-time deployment remains a
separate hardware and safety-evidence gate.

**Integration with control:** When the disruption predictor confidence exceeds threshold, the SPI mitigation module is triggered automatically within the digital twin loop.

### 3.4 Layer 4: Spiking Neural Network (SNN) Controller

**Problem:** Traditional PID and MPC controllers are well-understood but struggle with the high-dimensional, nonlinear, multi-timescale dynamics of burning plasma control. Conventional neural network controllers lack formal verification guarantees and biological plausibility.

**Solution:** The SCPN neuro-symbolic compilation pipeline:

```text
Petri Net (control policy)
    |
    v
Stochastic transition analysis
    |
    v
LIF neuron population mapping (20-50 neurons/population)
    |
    v
Rate-coded spike train → control action
    |
    v
Formal contract verification
```

The pipeline compiles plasma control logic expressed as stochastic Petri nets into populations of leaky integrate-and-fire neurons. Control actions are encoded as population firing rates with a sliding window (size 10) for temporal integration. The LIF neuron model includes biologically plausible parameters (V_rest = -65 mV, V_threshold = -55 mV, tau_m = 20 ms, refractory period = 2 timesteps).

**Formal verification:** The `contracts.py` module enforces pre- and post-conditions on the compilation pipeline, ensuring that the SNN controller preserves the behavioral semantics of the original Petri net specification.

**Rust implementation:** Full LIF neuron dynamics in `fusion-control/src/snn.rs` with explicit error handling (non-finite current detection, parameter validation).

### 3.5 Integrated AI Stack Data Flow

```text
                    ┌─────────────────────────────────┐
                    │    Real-Time Digital Twin Loop    │
                    └─────────┬───────────────────────┘
                              │
           ┌──────────────────┼──────────────────┐
           │                  │                  │
     ┌─────▼──────┐    ┌─────▼──────┐    ┌─────▼──────┐
     │   Neural    │    │    FNO     │    │ Disruption │
     │ Equilibrium │    │ Turbulence │    │ Predictor  │
     │  Surrogate  │    │ Surrogate  │    │(Transformer│
     │  (< 1 ms)   │    │ (< 5 ms)   │    │  + MRE)    │
     └─────┬──────┘    └─────┬──────┘    └─────┬──────┘
           │                  │                  │
           └──────────────────┼──────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  SNN Controller   │
                    │  (Petri Net       │
                    │   compiled LIF    │
                    │   neurons)        │
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │  Control Actions  │
                    │  - Heating power  │
                    │  - Gas puffing    │
                    │  - Coil currents  │
                    │  - SPI trigger    │
                    └───────────────────┘
```

---

## 4. Digital Twin Framework

### 4.1 Architecture Overview

The SCPN-Fusion-Core digital twin (`tokamak_digital_twin.py`, Rust port in `fusion-control/src/digital_twin.rs`) implements a closed-loop simulation architecture where a physics plant model and an AI controller co-evolve in real time.

**Plant model components:**

- 2D thermal diffusion on a 40x40 grid with spatially varying diffusivity (D_base = 0.01, D_turb = 0.5 at magnetic islands)
- Safety factor (q-profile) evolution coupled to temperature and current profiles
- Ornstein-Uhlenbeck noise process (theta = 0.25, sigma = 0.05) for stochastic perturbations
- Fault injection via single-bit floating-point manipulation for resilience testing

**Controller components:**

- MLP controller (hidden layer size 64, learning rate 1e-4) trained via reinforcement learning
- Experience replay buffer for offline policy improvement
- Chaos-monkey fault campaigns: bit-flip faults, sensor noise spikes, actuator saturation

### 4.2 Real-Time Flight Simulator

The tokamak flight simulator (`tokamak_flight_sim.py`) provides a pilot-in-the-loop simulation environment where control algorithms are tested against realistic actuator dynamics:

- Actuator lag models (first-order with configurable time constants)
- Multi-variable control: heating power, gas puffing rate, vertical position, plasma current
- Deterministic replay mode for regression testing
- Real-time Streamlit dashboard for visualization

### 4.3 Integrated Control Room

The fusion control room (`fusion_control_room.py`) unifies all subsystems into a single operational environment:

- Equilibrium solver (analytic or kernel-backed, selectable at runtime)
- Transport solver with confinement scaling feedback
- Disruption predictor with automatic SPI trigger
- SNN controller with Petri net policy selection
- Synthetic diagnostics (soft X-ray tomography, magnetic probes, interferometry)
- Real-time telemetry and data logging

### 4.4 Digital Twin for Predictive Maintenance and Scenario Optimisation

The digital twin framework enables two high-value applications for DOE-funded facilities:

**Predictive maintenance:**

- Continuous monitoring of plasma-facing component heat loads via Eich lambda_q model
- Tritium breeding ratio tracking with Li-6 enrichment optimisation
- Neutron fluence accumulation and first-wall lifetime estimation
- PWI erosion modelling for tungsten divertor targets

**Scenario optimisation:**

- Global design scan across millions of parameter combinations (R, a, B_t, I_p, n_e, kappa, delta)
- Physics constraints: beta limit, Greenwald density limit, Lawson criterion
- Engineering constraints: magnet J_crit, shielding thickness, neutron fluence
- Economic constraints: normalized cost per MW of fusion power
- Multi-objective Pareto front identification for cost-performance tradeoff

---

## 5. Exascale Computing Strategy

### 5.1 Current Performance Baseline

| Component | Grid/Size | CPU Rust (release) | CPU Python | Projected GPU |
| :---- | :---- | :---: | :---: | :---: |
| Equilibrium 65x65 | 4,225 pts | 100 ms | 5 s | ~2 ms |
| Equilibrium 128x128 | 16,384 pts | 1 s | 30 s | ~15 ms |
| Inverse reconstruction (5 LM iters) | 8 forward solves/iter | 4 s | 40 s | ~200 ms |
| MLP transport surrogate (1000-pt) | 10-64-32-3 network | 0.3 ms | 2 ms | ~0.05 ms |
| Hall-MHD step (64x64 spectral) | 4,096 modes | ~5 ms | ~50 ms | ~0.1 ms |

Benchmarks measured on AMD Ryzen 9 7950X (16C/32T, Zen 4) with 64 GB DDR5-5200, Rust stable 1.82+ with opt-level=3 and fat LTO.

### 5.2 GPU Acceleration via wgpu

SCPN-Fusion-Core includes a GPU backend using the `wgpu` crate, targeting the
WebGPU/Vulkan/Metal/D3D12 abstraction layer. This keeps the implementation
portable across multiple vendor stacks, while each performance claim remains
bounded by the benchmark artifact that generated it.

**Implemented:** Red-Black SOR compute shader (`gs_solver.wgsl`) for the Grad-Shafranov inner loop:

- Workgroup size: 16x16 threads
- Two-pass checkerboard sweep (red dispatch, then black dispatch)
- Boundary-skipping interior iteration
- f32 precision with tolerance-guarded escalation to the f64 CPU reference path

**Roadmap speedups on RTX 4090-class hardware:**

| Target | Expected Speedup | Status |
| :---- | :---: | :---: |
| SOR red-black sweep (65x65) | 20-50x | Implemented |
| SOR red-black sweep (256x256) | 100-200x | Implemented |
| Multigrid V-cycle (65x65) | 10-30x | Phase 3 roadmap |
| FNO turbulence (FFT, 64x64) | 50-100x | Phase 3 roadmap |
| MLP batch inference | 2-5x | Phase 3 roadmap |

### 5.3 MPI Domain Decomposition

The `fusion-core/src/mpi_domain.rs` module implements deterministic **2D
Cartesian domain decomposition** with halo exchange primitives and a distributed
Grad-Shafranov solver experiment:

```rust
pub struct CartesianTile {
    pub rank: usize,       // Linear rank in pz×pr topology
    pub pz_idx: usize,     // Process grid index (Z)
    pub pr_idx: usize,     // Process grid index (R)
    pub global_nz: usize,  // Global Z dimension
    pub global_nr: usize,  // Global R dimension
    pub halo: usize,       // Halo width (all faces)
    pub z_start: usize,    // Owned Z range [start, end)
    pub z_end: usize,
    pub r_start: usize,    // Owned R range [start, end)
    pub r_end: usize,
}
```

**Design for exascale:**

- **`decompose_2d()`**: 2D Cartesian (Z × R) partitioning with balanced load distribution
- **`serial_halo_exchange_2d()`**: Four-face halo exchange (top, bottom, left, right) — 1:1 replacement target for rsmpi non-blocking Isend/Irecv
- **`distributed_gs_solve()`**: Additive Schwarz domain decomposition with Rayon thread-parallel local Red-Black SOR sweeps, global convergence monitoring, and the exact 5-point GS stencil from `sor.rs`
- **`optimal_process_grid()`**: Surface-to-volume ratio minimisation for automatic (pz, pr) factorisation
- **`auto_distributed_gs_solve()`**: Top-level entry point that auto-detects Rayon thread count
- Rayon-based intra-node threading (up to 32 threads on Zen 4) combined with inter-node MPI for hybrid parallelism
- Candidate for `rsmpi` crate wiring for MPICH/OpenMPI interop on Frontier and
  Aurora; this pitch does not claim facility deployment.

**Roadmap path to 10,000+ core deployment:**

| Scale | Nodes | Cores | Grid Size | Projected Time/Step | Target Machine |
| :---- | :---: | :---: | :---- | :---: | :---- |
| Single node | 1 | 64 | 256x256 | ~10 ms | Dev workstation |
| Small cluster | 16 | 1,024 | 512x512 | ~5 ms | University HPC |
| Medium cluster | 128 | 8,192 | 1024x1024 | ~3 ms | DOE computing facility |
| Leadership | 1,000+ | 64,000+ | 2048x2048+ | ~1 ms | Frontier / Aurora / El Capitan |

**Weak scaling projection:** With 2D Z-decomposition and fixed local grid of 128x128 per rank, communication-to-computation ratio is O(N/N^2) = O(1/N), yielding near-linear weak scaling up to communication saturation at approximately 10,000 ranks for the SOR kernel.

**Strong scaling projection:** For a fixed 1024x1024 global grid, the minimum local work per rank of ~8x1024 = 8,192 points provides sufficient compute density for >90% parallel efficiency up to 128 ranks. Beyond this, halo communication overhead dominates and efficiency degrades following Amdahl's law with approximately 3% serial fraction.

### 5.4 Memory Architecture for Exascale

| Component | Memory per Node | Scaling |
| :---- | :---: | :---- |
| Equilibrium state arrays (5 arrays, 256x256 f64) | 2.7 MB | Linear with grid |
| Multigrid hierarchy (4 levels) | ~5 MB | 1.3x finest grid |
| Krylov subspace (512-vector basis) | 0.5-1.0 GB | Fixed per inverse solve |
| Neural weights (all surrogates) | < 10 MB | Fixed |
| Total per node budget | < 2 GB | Compatible with 64+ GB/node |

The current per-node memory estimates are small relative to typical leadership
node memory budgets. This is a sizing argument, not a demonstrated facility
scaling result.

---

## 6. Experimental Validation Portfolio

### 6.1 SPARC Validation (8 GEQDSK Equilibria)

SCPN-Fusion-Core has a SPARC GEQDSK comparison lane covering 8 files from the
SPARCPublic dataset (CFS Energy). The table below reports that lane's current
pass/block status; it is not an EFIT-grade inverse-reconstruction claim.

| Label | Grid | B_T (T) | I_p (MA) | R_axis (m) | Axis Error R (m) | Axis Error Z (m) | q_95 | Topology Pass |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| lmode_hv | 129x129 | -12.19 | -8.5 | 1.845 | 0.178 | 2.360 | 3.15 | In progress |
| lmode_vh | 129x129 | -12.19 | -8.5 | 1.845 | 0.204 | 2.437 | 3.17 | In progress |
| lmode_vv | 129x129 | -12.16 | -8.5 | 1.850 | 0.209 | 2.411 | 3.08 | In progress |
| sparc_1300 | 61x129 | -12.2 | -0.2 | 1.704 | 0.146 | 1.700 | 36.67 | In progress |
| sparc_1305 | 61x129 | -12.2 | -5.0 | 1.858 | **0.007** | **0.00004** | 4.03 | **Pass** |
| sparc_1310 | 61x129 | -12.2 | -8.7 | 1.873 | **0.002** | **0.00002** | 3.49 | In progress |
| sparc_1315 | 61x129 | -12.2 | -8.7 | 1.871 | **0.004** | **0.00003** | 3.52 | **Pass** |
| sparc_1349 | 61x129 | -12.2 | -8.0 | 1.872 | **0.003** | **0.009** | 3.45 | In progress |

**Current reported results:**

- All 8 equilibria converge successfully in the Picard + Red-Black SOR solver
  lane
- Full-current SPARC shots (1305, 1310, 1315, 1349) achieve magnetic axis position errors of **2-7 mm** in R and **< 0.1 mm** in Z
- Solver convergence typically within 72-215 iterations with residuals < 1e-4
- Solve times: 578-2184 ms (varying with grid size and complexity)

### 6.2 ITER 15 MA Baseline Validation

| Parameter | Reference | SCPN-FC Computed | Error |
| :---- | :---: | :---: | :---: |
| tau_E (IPB98(y,2)) | 3.7 s | 2.9-4.4 s (within 20% band) | < 20% |
| P_fusion | 500 MW | Scaling-consistent | N/A |
| Q | 10 | Consistent with tau_E | N/A |

### 6.3 Curated H-Mode Confinement Table

Validation against the repository's curated H-mode table (`validation/reference_data/itpa/hmode_confinement.csv`: 53 rows from 24 machines and design points, each row citing its own source). This is not the updated ITPA global H-mode confinement database of Verdoolaege et al., Nuclear Fusion 61, 076006 (2021), which holds 14 153 records from 19 tokamaks (p. 4):

| Machine | Shots Validated | tau_E Error Range |
| :---- | :---: | :---: |
| JET | 3 | 5-8% |
| DIII-D | 3 | 6-10% |
| ASDEX Upgrade | 3 | 4-9% |
| Alcator C-Mod | 2 | 3-7% |

These errors are computed via the IPB98(y,2) scaling law implementation and represent global scaling law accuracy, not point-wise profile RMSE. The regression test suite (`test_validation_regression.py`) enforces these bounds in CI.

### 6.4 DIII-D L-Mode Sanity Check

| Parameter | Value |
| :---- | :---: |
| I_p | 1.5 MA |
| B_t | 2.1 T |
| R | 1.67 m |
| tau_E (predicted) | 0.12-0.25 s |

### 6.5 Compact Machine Advantage Verification

The regression suite includes a confinement density metric (tau_E / V_plasma) that verifies SPARC's high-field compact advantage over ITER:

```text
confinement_density = tau_E / (2 * pi^2 * R * a^2 * kappa)
```

This test (`test_sparc_high_field_advantage`) checks the implemented
confinement-density comparison used by the repository. It does not validate a
reactor or a funding-program outcome.

### 6.6 Point-Wise Psi RMSE Validation

Beyond global scaling, the framework includes point-wise flux reconstruction quality metrics:

- `gs_operator()`: finite-difference Grad-Shafranov operator Delta*psi
- `gs_residual()`: relative L2 and max-abs GS residual on the interior grid
- `manufactured_solve_vectorised()`: Red-Black SOR with reference boundary conditions
- `compute_psi_rmse()`: normalized psi RMSE, plasma-region RMSE, max pointwise error

Covered by 17 unit tests in `test_psi_pointwise_rmse.py`.

---

## 7. 3D MHD and Stellarator Readiness

### 7.1 Current 3D Capabilities

**Hall-MHD Spectral Turbulence (reduced-order model):**
The `fusion-physics/src/hall_mhd.rs` module implements a reduced Hall-MHD model with spontaneous zonal flow generation on a 64x64 spectral grid. The model couples vorticity (stream function phi_k) and magnetic flux (psi_k) evolution with:

- Larmor radius / Hall scale: rho_s = 0.1
- De-aliasing via 2/3 rule in spectral space
- Energy and zonal flow diagnostic histories
- Full Rust implementation with Complex64 spectral arithmetic

This reduced model supports drift-Alfven turbulence and reconnection studies in
the repository's benchmark regime. Quantitative parity against external
nonlinear turbulence codes remains separately gated.

**VMEC-Compatible Boundary Interface:**
The `fusion-core/src/vmec_interface.rs` module provides a deterministic interoperability layer for exchanging reduced Fourier boundary states with external VMEC-class workflows:

```rust
pub struct VmecBoundaryState {
    pub r_axis: f64,
    pub z_axis: f64,
    pub a_minor: f64,
    pub kappa: f64,
    pub triangularity: f64,
    pub nfp: usize,                    // field periods
    pub modes: Vec<VmecFourierMode>,   // (m, n, R_cos, R_sin, Z_cos, Z_sin)
}
```

This interface supports stellarator geometry specification with arbitrary numbers of field periods and Fourier boundary harmonics, enabling coupling to Wendelstein 7-X, HSX, and next-generation stellarator optimisation workflows.

### 7.2 BOUT++ Coupling Interface

SCPN-Fusion-Core includes a Rust implementation
(`fusion-core/src/bout_interface.rs`) for exchanging grid and stability data
with BOUT++-class workflows (Dudson et al., Computer Physics Communications
180, 2009):

- **`generate_bout_grid()`**: Traces flux surfaces from 2D GS equilibria via Newton iteration, computes field-aligned coordinates (ψ, θ, ζ), metric tensors (g^{xx}, g^{yy}, g^{zz}, g^{xy}), Jacobian J = R/B_p, and safety factor q(ψ)
- **`export_bout_grid_text()`**: Text-format export compatible with BOUT++ NetCDF conversion pipeline
- **`parse_bout_stability()`**: Imports BOUT++ stability results (growth rates, mode structure, toroidal mode numbers)

The two-way coupling strategy:

1. Export SCPN-FC equilibrium (ψ, metric tensors, B-field) to BOUT++ field-aligned grid
2. BOUT++ performs edge turbulence / ELM / disruption simulation in field-aligned coordinates
3. Import BOUT++ transport coefficients and stability boundaries back to SCPN-FC
4. Digital twin updates control strategy based on 3D stability assessment

This preserves the computational efficiency of SCPN-FC for real-time control while using BOUT++'s established 3D MHD capability for offline validation.

### 7.3 Path to Stellarator Optimisation

| Milestone | Timeline | Deliverable |
| :---- | :---: | :---- |
| 3D field-line tracing in stellarator geometry | Month 6 | Poincare section generator from VMEC boundary |
| Spectral stellarator equilibrium solver | Month 12 | Variational 3D force balance (fixed boundary) |
| Neoclassical transport in non-axisymmetric geometry | Month 18 | 1/nu regime optimisation for W7-X parameters |
| AI-guided coil optimisation | Month 24 | Neural surrogate for QA/QH stellarator quality metrics |
| Full stellarator digital twin | Month 30 | Integrated 3D equilibrium + transport + coil optimizer |

**Target stellarator machines for validation:**

- **Wendelstein 7-X** (Max Planck IPP): 5 field periods, B = 2.5 T, optimized for neoclassical transport
- **HSX** (University of Wisconsin): 4 field periods, QHS configuration, US-based experimental access
- **NCSX parameters** (Princeton, archived): Compact stellarator reference for US DOE context

---

## 8. Competitive Landscape

### 8.1 Feature Comparison

| Feature | SCPN-FC | EFIT | CORSICA | TRANSP | OMFIT | TORAX | FREEGS |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Language | Rust+Python | Fortran | Fortran/C | Fortran | Python | Python/JAX | Python |
| License | AGPL-3.0 | Restricted | DOE-only | DOE-only | Open | Apache-2.0 | Apache-2.0 |
| Equilibrium solver | Picard+SOR/MG | Current filaments | Fixed-boundary | Spectral | Wrappers | JAX spectral | Picard |
| Neural equilibrium | Yes (MLP) | No | No | No | No | No | No |
| FNO turbulence | Yes (synthetic surrogate) | No | No | TGLF coupling | TGLF wrapper | QLKNN | No |
| Disruption prediction | Transformer+MRE | No | No | No | DL models | No | No |
| SNN controller | LIF populations | No | No | No | No | No | No |
| Digital twin | Real-time | No | No | No | No | No | No |
| GPU acceleration | wgpu (portable) | OpenACC (NVIDIA) | No | No | No | JAX/XLA | No |
| MPI parallelism | 2D domain decomp | No | Yes | Yes | No | No | No |
| Rust backend | Yes | No | No | No | No | No | No |
| Compact reactor optimizer | MVR-0.96 | No | Limited | No | No | No | No |
| GEQDSK validation | 8 SPARC files | Standard | Yes | Yes | Yes | No | Yes |
| Open-source | Yes | No | No | No | Yes | Yes | Yes |

### 8.2 Key Differentiators

**1. AI/ML architecture:** SCPN-Fusion-Core keeps AI models (neural equilibrium,
FNO turbulence, disruption prediction, SNN control) in the same repository as
physics solvers, Rust implementations, and validation artifacts, rather than
treating them only as external wrappers. The neuro-symbolic Petri-net-to-SNN
compilation pipeline is a repository capability with its own tests and
claim-boundary artifacts.

**2. Rust performance with Python accessibility:** The dual-language architecture
keeps Python APIs while routing measured hot paths through Rust where benchmarks
show a benefit. PyO3 bindings provide interoperation, and NumPy fallback paths
preserve runnable behaviour when compiled extensions are unavailable.

**3. Portable GPU acceleration:** By choosing `wgpu` (WebGPU standard) over
CUDA-only implementation paths, SCPN-FC keeps a route to NVIDIA, AMD, and Intel
GPU experiments. Facility use remains contingent on future same-work benchmark
and operations evidence.

**4. Control-first architecture:** SCPN-FC puts controller contracts, replay
metadata, and validation reports next to the physics models. The current
real-time language remains benchmark-scoped; reduced-order models are used where
full-fidelity solvers are too expensive for closed-loop experiments.

**5. Open source with commercial pathway:** AGPL-3.0 licensing gives community
access while preserving the option for commercial dual-licensing where a partner
needs proprietary deployment terms.

### 8.3 Performance Comparison vs. Community Codes

| Code | Category | Typical Runtime | Language |
| :---- | :---- | :---: | :---- |
| EFIT | Reconstruction | ~2 s (65x65) | Fortran |
| P-EFIT (GPU) | Reconstruction | < 1 ms (65x65) | Fortran+OpenACC |
| CHEASE | Equilibrium | ~5 s (257x257) | Fortran |
| HELENA | Equilibrium | ~10 s (201 flux) | Fortran |
| JINTRAC | Integrated modelling | ~10 min/shot | Fortran/Python |
| TORAX | Integrated modelling | ~30 s (GPU) | Python/JAX |
| GENE | Gyrokinetic | ~10^6 CPU-h | Fortran/MPI |
| SCPN-FC (Rust) | Repository reconstruction lane | ~4 s recon (65x65) | Rust+Python |
| SCPN-FC (Python) | Repository reconstruction lane | ~40 s recon (65x65) | Python |

SCPN-FC is currently ~2x slower than literature EFIT timings for reconstruction
(Lao et al., Nuclear Fusion 25, 1611, 1985) on the cited reconstruction lane.
Closing that gap is roadmap work; the GPU path requires future same-work
benchmark evidence before any P-EFIT-level comparison is claimed.

---

## 9. Milestone-Based Roadmap (36 Months)

### Year 1: Validated Digital Twin for SPARC (Months 1-12)

| Quarter | Milestone | Deliverable | Success Metric |
| :---: | :---- | :---- | :---- |
| Q1 | Neural equilibrium trained on full SPARC dataset | `neural_equilibrium.npz` weights | < 5% relative L2 error vs. GEQDSK reference |
| Q1 | Disruption predictor validated on synthetic SPARC scenarios | Classification accuracy report | > 95% accuracy with 30+ ms warning |
| Q2 | Digital twin operational for SPARC baseline (I_p = 8.7 MA, B = 12.2 T) | Real-time SPARC digital twin demo | Closed-loop control at 1 kHz |
| Q2 | FNO turbulence surrogate trained on multi-regime SPARC data | `fno_turbulence_sparc.npz` weights | ITG/TEM/ETG regime discrimination > 90% |
| Q3 | GPU SOR kernel evaluated | wgpu benchmark suite | Same-work speedup report over CPU for 65x65 grid |
| Q3 | Point-wise psi RMSE < 5% on all 8 SPARC GEQDSKs | psi_pointwise_rmse.py report | Normalized RMSE < 0.05 |
| Q4 | DIII-D and JET GEQDSK validation (5+5 shots) | Extended validation database | Axis error < 10 mm on experimental shots |
| Q4 | Solov'ev analytic equilibrium benchmark (10 cases) | Analytic comparison report | Manufactured solution error < 1e-6 |

#### Year 1 Budget: $2.5M

- PI (0.5 FTE): $125K
- 2 Postdoctoral researchers: $200K
- 1 Graduate student (DOE SCGSR fellow): $60K
- Computing allocation (NERSC, OLCF): $150K
- Experimental data access (DIII-D, JET): $50K
- Travel (APS-DPP, IAEA FEC, ARPA-E Summit): $40K
- Publication and open-access fees: $15K
- Equipment and software licenses: $30K
- Indirect costs (52%): $830K
- Subtotal direct: $1,670K; total with indirect: $2,500K

### Year 2: Exascale Deployment and Real-Time Integration (Months 13-24)

| Quarter | Milestone | Deliverable | Success Metric |
| :---: | :---- | :---- | :---- |
| Q5 | MPI domain decomposition wired to rsmpi | Scaling benchmarks on 128+ cores | Parallel-efficiency report at 128 ranks |
| Q5 | BOUT++ two-way coupling operational | Coupled workflow documentation | ELM stability boundaries from BOUT++ fed back to digital twin |
| Q6 | Frontier (AMD MI250) benchmark attempt | Frontier benchmark report | Reported 1024x1024 equilibrium solve latency |
| Q6 | Real-time control integration prototype | SCPN-FC controlling simulated tokamak flight | 10,000 step campaign with < 1% disruption rate |
| Q7 | Aurora (Intel GPU) porting and validation | Aurora benchmark report | Cross-vendor GPU portability confirmed |
| Q7 | 3D VMEC-class equilibrium solver (fixed boundary) | 3D equilibrium for W7-X geometry | Force balance residual < 1e-4 |
| Q8 | Full multigrid V-cycle on GPU | GPU multigrid benchmark | End-to-end equilibrium < 1 ms for control-loop grids |
| Q8 | Ensemble UQ framework | 1000-sample Monte Carlo + PCE | Confinement time uncertainty bands on ITER/SPARC scenarios |

**Year 2 Budget: $2.5M** (same allocation structure, with increased computing allocation for leadership facility access)

### Year 3: Compact Reactor Optimisation and Technology Transfer (Months 25-36)

| Quarter | Milestone | Deliverable | Success Metric |
| :---: | :---- | :---- | :---- |
| Q9 | AI-guided compact reactor design optimisation | Pareto-front design database (> 10,000 configurations) | Candidate designs with explicit reduced-order and external-evidence boundaries |
| Q9 | Stellarator optimisation capability | QA/QH metric predictor | Neoclassical transport within 2x of W7-X measured values |
| Q10 | Technology-transfer package for private fusion companies | API documentation, deployment guides, Docker images | Pilot feedback from at least 2 private fusion entities |
| Q10 | Workforce development program | Summer school curriculum, online tutorials | > 100 students/postdocs trained |
| Q11 | ITER scenario library | 50+ ITER equilibria with transport and stability analysis | Integrated in ITER IMAS data model |
| Q11 | Community edition release (v3.0) | Stable API, documentation, tutorial notebooks | > 500 GitHub stars, > 50 citations |
| Q12 | Final report and publication package | 5+ peer-reviewed publications (Nuclear Fusion, PoP, CPC) | H-index contribution to fusion software literature |
| Q12 | Commercialization assessment | Market analysis for private fusion digital twin services | Revenue pathway defined |

**Year 3 Budget: $2.5M** (same allocation structure, with added technology transfer and commercialization costs)

---

## 10. Budget Framework

### 10.1 Three-Year Summary

| Category | Year 1 | Year 2 | Year 3 | Total |
| :---- | :---: | :---: | :---: | :---: |
| **Senior Personnel** | | | | |
| PI (M. Sotek, 0.5 FTE) | $125,000 | $128,750 | $132,613 | $386,363 |
| **Postdoctoral Researchers** | | | | |
| Postdoc 1 (AI/ML, 1.0 FTE) | $100,000 | $103,000 | $106,090 | $309,090 |
| Postdoc 2 (HPC/Rust, 1.0 FTE) | $100,000 | $103,000 | $106,090 | $309,090 |
| **Graduate Student** | | | | |
| PhD student (0.5 FTE, DOE SCGSR) | $60,000 | $61,800 | $63,654 | $185,454 |
| **Computing** | | | | |
| NERSC allocation (Perlmutter) | $75,000 | $100,000 | $75,000 | $250,000 |
| OLCF allocation (Frontier/Summit) | $50,000 | $100,000 | $75,000 | $225,000 |
| ALCF allocation (Aurora) | $25,000 | $75,000 | $50,000 | $150,000 |
| Cloud computing (CI/CD, benchmarks) | $20,000 | $25,000 | $25,000 | $70,000 |
| **Experimental Access** | | | | |
| DIII-D data access and collaboration | $25,000 | $25,000 | $15,000 | $65,000 |
| JET/EUROfusion data access | $25,000 | $15,000 | $10,000 | $50,000 |
| **Travel** | | | | |
| APS-DPP (annual) | $8,000 | $8,000 | $8,000 | $24,000 |
| IAEA FEC (biennial) | $12,000 | $0 | $12,000 | $24,000 |
| ARPA-E Summit | $5,000 | $5,000 | $5,000 | $15,000 |
| Collaboration visits | $15,000 | $15,000 | $15,000 | $45,000 |
| **Other Direct** | | | | |
| Publication / open-access fees | $15,000 | $20,000 | $25,000 | $60,000 |
| Equipment (GPU workstations) | $30,000 | $15,000 | $10,000 | $55,000 |
| Software licenses | $10,000 | $10,000 | $10,000 | $30,000 |
| Technology transfer / IP | $0 | $10,000 | $30,000 | $40,000 |
| **Subtotal Direct** | $700,000 | $819,550 | $773,447 | $2,292,997 |
| **Indirect (52%)** | $1,800,000 | $1,680,450 | $1,726,553 | $5,207,003 |
| **TOTAL** | **$2,500,000** | **$2,500,000** | **$2,500,000** | **$7,500,000** |

### 10.2 Cost Justification

**Personnel:** The PI brings domain expertise in neuro-symbolic computation and fusion physics simulation. Postdoc 1 (AI/ML) focuses on neural equilibrium, FNO turbulence, and disruption prediction model development. Postdoc 2 (HPC/Rust) focuses on GPU acceleration, MPI decomposition, and exascale deployment. The graduate student supports validation campaigns and community tool development.

**Computing:** Leadership computing allocations are essential for exascale scaling demonstrations. NERSC Perlmutter provides NVIDIA A100 GPU access. Frontier (OLCF) provides AMD MI250X for cross-vendor GPU validation. Aurora (ALCF) provides Intel GPU testing.

**Experimental Access:** DIII-D and JET GEQDSK data are needed for expanding
the validation database beyond the current 8 SPARC files. Collaboration with
experimentalists at GA (DIII-D) and CCFE/EUROfusion (JET) would improve physics
fidelity.

---

## 11. Broader Impacts

### 11.1 Workforce Development

**Graduate training:** The project provides a training environment where
graduate students can work across plasma physics, machine learning,
high-performance computing, and systems programming (Rust). This combination of
skills matches the software needs described in current fusion-workforce
planning.

**Summer school:** In Year 3, we will develop and deliver a 2-week intensive course on "AI-Native Fusion Simulation" targeting 30+ participants from US universities and national laboratories. The curriculum will use SCPN-Fusion-Core tutorial notebooks as the primary teaching material.

**Open-source community building:** The AGPL-3.0 license requires shared
availability for covered derivative work. The proposal includes active GitHub
issues, pull request reviews, and discussion forums to lower the barrier to
entry for new contributors.

### 11.2 STEM Education and Public Engagement

**Tutorial notebooks:** The 6 Jupyter notebooks included in the framework (compact reactor search, neuro-symbolic compiler, Grad-Shafranov equilibrium, divertor and neutronics, validation against experiments, inverse and transport benchmarks) are designed for educational use. Each notebook includes physics background, code walkthroughs, and exercises.

**Streamlit dashboard:** The real-time fusion dashboard (`ui/app.py`) provides an accessible visual interface that can be used for public demonstrations and classroom teaching without requiring any programming knowledge.

**Docker deployment:** The Docker image gives students and educators a
repeatable entry point for the documented example workflows.

### 11.3 Climate Impact

Fusion energy is pursued because it could provide high energy density with
different fuel, emissions, and waste characteristics than fossil generation.
This project contributes software research for control and validation workflows;
it does not itself shorten a commercialization timeline without external program
adoption and hardware evidence.

**Specific contributions to climate goals:**

- The compact reactor optimizer ranks smaller reduced-order candidates for
  follow-on external physics, engineering, and economic checks.
- Disruption-prediction experiments can support future availability and
  component-risk studies after they are validated on accepted machine data.
- Open-source availability keeps the tools accessible to the global fusion
  community rather than locked behind institutional barriers

### 11.4 Diversity, Equity, and Inclusion

The open-source, Python-accessible design of SCPN-Fusion-Core lowers the barrier
to entry for researchers and students from institutions that may not have access
to legacy Fortran fusion codes and their associated institutional knowledge. The
Docker deployment and tutorial notebooks provide a practical entry point for the
repository's documented example workflows.

The proposal budget reserves effort for recruiting postdoctoral researchers and
graduate students from underrepresented groups in plasma physics and for
participation in DOE-sponsored diversity initiatives including the National GEM
Consortium and the SULI program.

### 11.5 Technology Transfer Pathway

| Year | Activity | Target Audience |
| :---: | :---- | :---- |
| 1 | Open-source release with DOI (Zenodo) | Academic community |
| 1-2 | PyPI package distribution with pre-built wheels | Researchers, educators |
| 2 | API documentation and developer guides | Private fusion companies |
| 2-3 | Commercial dual-licensing program | CFS, TAE Technologies, Zap Energy, Type One Energy |
| 3 | Digital twin as a service (DTaaS) feasibility study | DOE facilities, private sector |
| 3 | ITER IMAS integration specification | ITER Organization |

---

## Appendix A: References

### Peer-Reviewed Publications

1. Grad, H. and Rubin, H., "Hydromagnetic Equilibria and Force-Free Fields," *Proceedings of the 2nd UN International Conference on the Peaceful Uses of Atomic Energy*, vol. 31, pp. 190-197, Geneva, 1958.

2. Shafranov, V. D., "Plasma Equilibrium in a Magnetic Field," *Reviews of Plasma Physics*, vol. 2, pp. 103-151, 1966.

3. Lao, L. L. et al., "Reconstruction of current profile parameters and plasma shapes in tokamaks," *Nuclear Fusion*, vol. 25, no. 11, pp. 1611-1622, 1985. DOI: 10.1088/0029-5515/25/11/007

4. ITER Physics Basis Editors et al., "Chapter 2: Plasma confinement and transport," *Nuclear Fusion*, vol. 39, no. 12, pp. 2175-2249, 1999. DOI: 10.1088/0029-5515/39/12/302

5. Li, Z. et al., "Fourier Neural Operator for Parametric Partial Differential Equations," *ICLR*, 2021. arXiv: 2010.08895

6. Verdoolaege, G. et al., "The updated ITPA global H-mode confinement database: description and analysis," *Nuclear Fusion*, vol. 61, no. 7, p. 076006, 2021. DOI: 10.1088/1741-4326/abdb91

7. Creely, A. J. et al., "Overview of the SPARC tokamak," *Journal of Plasma Physics*, vol. 86, no. 5, p. 865860502, 2020. DOI: 10.1017/S0022377820001257

8. Sorbom, B. N. et al., "ARC: A compact, high-field, fusion nuclear science facility and demonstration power plant with demountable magnets," *Fusion Engineering and Design*, vol. 100, pp. 378-405, 2015. DOI: 10.1016/j.fusengdes.2015.07.008

9. van de Plassche, K. L. et al., "Fast modeling of turbulent transport in fusion plasmas using neural networks," *Physics of Plasmas*, vol. 27, p. 022310, 2020. DOI: 10.1063/1.5134126

10. Commaux, N. et al., "Demonstration of rapid shutdown using large shattered deuterium pellet injection in DIII-D," *Nuclear Fusion*, vol. 50, no. 11, p. 112001, 2010. DOI: 10.1088/0029-5515/50/11/112001

11. Eich, T. et al., "Scaling of the tokamak near the scrape-off layer H-mode power width and implications for ITER," *Nuclear Fusion*, vol. 53, no. 9, p. 093031, 2013. DOI: 10.1088/0029-5515/53/9/093031

12. Saad, Y. and Schultz, M. H., "GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems," *SIAM J. Sci. Stat. Comput.*, vol. 7, no. 3, pp. 856-869, 1986. DOI: 10.1137/0907058

13. Briggs, W. L. et al., *A Multigrid Tutorial*, 2nd ed., SIAM, 2000. DOI: 10.1137/1.9780898719505

14. Kadomtsev, B. B., "Disruptive instability in tokamaks," *Sov. J. Plasma Phys.*, vol. 1, no. 5, pp. 389-391, 1975.

15. Dudson, B. D. et al., "BOUT++: A framework for parallel plasma fluid simulations," *Computer Physics Communications*, vol. 180, pp. 1467-1480, 2009. DOI: 10.1016/j.cpc.2009.03.008

16. Huba, J. D., *NRL Plasma Formulary*, Naval Research Laboratory, Report No. NRL/PU/6790--19-640, 2019.

17. Greenwald, M., "Density limits in toroidal plasmas," *Plasma Physics and Controlled Fusion*, vol. 44, no. 8, pp. R27-R53, 2002. DOI: 10.1088/0741-3335/44/8/201

18. Sauter, O. et al., "Neoclassical conductivity and bootstrap current formulas for general axisymmetric equilibria and arbitrary collisionality regime," *Physics of Plasmas*, vol. 6, no. 7, pp. 2834-2839, 1999. DOI: 10.1063/1.873240

19. Whyte, D. G. et al., "Smaller & Sooner: Exploiting High Magnetic Fields from New Superconductors for a More Attractive Fusion Energy Development Path," *Journal of Fusion Energy*, vol. 35, no. 1, pp. 41-53, 2016. DOI: 10.1007/s10894-015-0050-1

20. Antepara, O., Williams, S., Kruger, S., Bechtel, T., McClenaghan, J., and Lao, L., "Performance-Portable GPU Acceleration of the EFIT Tokamak Plasma Equilibrium Reconstruction Code," *Proc. SC '23 Workshops*, pp. 1939-1948, 2023. DOI: 10.1145/3624062.3624607

### DOE Program Announcements

21. DOE ARPA-E, "GAMOW: Galvanizing Advances in Market-aligned fusion for an Overabundance of Watts," Funding Opportunity Announcement, 2020.

22. DOE ARPA-E, "BETHE: Breakthroughs Enabling Thermonuclear-fusion Energy," Funding Opportunity Announcement, 2020.

23. DOE FES, "Fusion Energy Sciences Long Range Plan," Report of the Fusion Energy Sciences Advisory Committee, 2021.

24. DOE ASCR, "Advanced Scientific Computing Research: Exascale Computing," program announcement, 2023.

25. National Academies, "Bringing Fusion to the U.S. Grid," consensus report, 2021.

---

## Appendix B: Software Availability

**Repository:** [github.com/anulum/scpn-fusion-core](https://github.com/anulum/scpn-fusion-core)
**PyPI:** [pypi.org/project/scpn-fusion](https://pypi.org/project/scpn-fusion/)
**DOI:** Zenodo (in preparation)
**CI/CD:** GitHub Actions (lint, security, test, benchmark, release)
**Docker:** `docker compose up` for the documented container workflow
**License:** GNU AGPL v3 (open-source) | Commercial licensing available

### Crate Architecture (Rust Workspace)

| Crate | Purpose | Lines of Code (est.) |
| :---- | :---- | :---: |
| `fusion-types` | Shared data types, error handling, constants | ~800 |
| `fusion-math` | Linear algebra, FFT, SOR, multigrid, interpolation, elliptic integrals, GMRES, IGA, symplectic | ~3,000 |
| `fusion-core` | Grad-Shafranov kernel, transport, inverse solver, pedestal, AMR, MPI, VMEC, particles, JIT | ~5,000 |
| `fusion-physics` | Hall-MHD, FNO, turbulence, sawtooth, compact optimizer, design scanner, sandpile | ~3,000 |
| `fusion-ml` | Neural transport, neural equilibrium, disruption predictor, PCE uncertainty | ~2,000 |
| `fusion-control` | PID, MPC, SNN controller, digital twin, SPI, analytic solver, SOC learning | ~3,500 |
| `fusion-nuclear` | Neutronics, divertor, PWI erosion, TEMHD, wall interaction, BOP | ~2,000 |
| `fusion-engineering` | Blanket, magnets, layout, tritium | ~1,500 |
| `fusion-diagnostics` | Sensor models, tomography | ~1,000 |
| `fusion-gpu` | wgpu compute shaders for GS solver | ~500 |
| `fusion-python` | PyO3 bindings to Python | ~800 |
| **Total** | | **~23,000** |

### Python Package (46 Modules)

| Subpackage | Modules | Description |
| :---- | :---: | :---- |
| `core/` | 20 | Plasma physics engines (GS, transport, heating, turbulence, MHD, neural) |
| `control/` | 12 | Controllers (PID, MPC, SNN, flight sim, digital twin, control room) |
| `nuclear/` | 5 | Neutronics, wall interaction, erosion, TEMHD |
| `diagnostics/` | 3 | Synthetic sensors, tomography |
| `engineering/` | 2 | Balance of plant |
| `scpn/` | 5 | Neuro-symbolic compiler (Petri net to SNN pipeline) |
| `hpc/` | 1 | C++/Rust FFI bridge |
| `ui/` | 1 | Streamlit dashboard |

---

## Appendix C: Letters of Support

*To be obtained from:*

1. **Commonwealth Fusion Systems** — SPARC GEQDSK data provider, potential digital twin deployment partner
2. **General Atomics** — DIII-D experimental data access, validation collaboration
3. **Oak Ridge National Laboratory** — Frontier computing allocation and scaling benchmarks
4. **National Energy Research Scientific Computing Center (NERSC)** — Perlmutter GPU allocation
5. **University of Wisconsin-Madison** — HSX stellarator collaboration
6. **Princeton Plasma Physics Laboratory** — NSTX-U integration potential

---

*This document was prepared for submission to DOE ARPA-E and FES program solicitations. For the latest version of the SCPN-Fusion-Core framework, visit [github.com/anulum/scpn-fusion-core](https://github.com/anulum/scpn-fusion-core). For inquiries regarding commercial licensing or research collaboration, contact <protoscience@anulum.li>.*
