# Architecture

SCPN Fusion Core is a three-tier plasma physics framework: a Rust GPU/WGPU
compute engine, a Python equilibrium/transport/control layer, and a
validation pipeline backed by real tokamak data.

The [generated inventory](docs/_generated/capability_snapshot.md) counts the modules,
crates, tests and workflows. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the
layers in detail.

## Python Subsystems

### `core/`

Equilibrium, transport, neural surrogates, gyrokinetic, MHD, disruptions, and
edge physics.

| Subarea | Key Modules |
| --------- | ------------- |
| GS equilibrium | `fusion_kernel`, `force_balance`, `amr_patch`, `neural_equilibrium` |
| JAX solvers | `jax_gs_solver`, `jax_neural_equilibrium`, `jax_solvers` (Thomas + Crank-Nicolson) |
| Transport | `integrated_transport_solver`, `jax_transport_solver`, `neural_transport`, `scaling_laws`, `neoclassical` |
| GK three-path | Native linear eigenvalue, quasilinear flux, 5 external interfaces (TGLF, GENE, GS2, CGYRO, QuaLiKiz), OOD detection, correction, scheduling, online learning, verification |
| MHD stability | `stability_mhd`, `mhd_sawtooth`, `hall_mhd_discovery`, `stability_analyzer` |
| Disruptions | `disruption_sequence`, `locked_mode`, `tearing_mode_coupling` |
| Edge physics | `eped_pedestal`, `divertor_thermal_sim`, `blob_transport`, `marfe`, `lh_transition` |
| Neural surrogates | `fno_training`, `fno_jax_training`, `fno_turbulence_suppressor`, `gyro_swin_surrogate`, `pretrained_surrogates`, `neural_turbulence` |
| Scenario | `integrated_scenario`, `compact_reactor_optimizer`, `global_design_scanner`, `plasma_startup` |
| IMAS & GEQDSK | `imas_adapter`, `imas_equilibrium_io`, `eqdsk` |
| Geometry & 3D | `equilibrium_3d`, `fieldline_3d`, `geometry_3d`, `vmec_lite` |
| UQ & config | `uncertainty`, `config_schema`, `state_space`, `gpu_runtime`, `quantum_bridge` |
| Remaining | turbulence oracle, WDM engine, heating/neutronics contracts, RF heating, sandpile reactor, etc. |

### `control/`

Real-time plasma control: classical, robust, optimal, neural, and RL.

| Subarea | Key Modules |
| --------- | ------------- |
| Classical | PID, LQR, fusion control room |
| Robust | H-infinity, mu-synthesis, RWM feedback |
| Optimal | `fusion_optimal_control`, `neural_surrogate_mpc`, `fusion_nmpc_jax` |
| Neural / SNN | `neuro_cybernetic_controller`, `nengo_snn_wrapper`, SNN compiler target |
| RL | `gym_tokamak_env`, advanced SOC fusion learning |
| Free-boundary | free-boundary tracking, state estimator (EKF), volt-second manager |
| Disruption | `disruption_predictor`, `disruption_contracts`, `spi_mitigation`, `spi_ablation` |
| Burn / scenario | burn controller, detachment controller, density controller, fueling mode |
| Runtime | `jax_traceable_runtime`, `rust_flight_sim_wrapper`, `tokamak_flight_sim`, `tokamak_digital_twin` |
| Infrastructure | `hil_harness`, `replay_pipeline`, `digital_twin_ingest`, `director_interface`, `torax_hybrid_loop`, `analytic_solver` |
| Edge physics | `fokker_planck_re`, `halo_re_physics`, runaway electrons |
| Remaining | orbit following, pellet injection, plasma-wall interaction, etc. |

### `phase/`

Phase dynamics subpackage bridging SCPN oscillator theory to plasma physics.

| Module | Purpose |
| -------- | --------- |
| `kuramoto` | Mean-field Kuramoto-Sakaguchi step |
| `upde` | Unified Phase Dynamics Equation solver |
| `adaptive_knm` | Adaptive coupling matrix K_nm |
| `gk_upde_bridge` | Gyrokinetic-to-UPDE coupling |
| `plasma_knm` | Plasma-physics-derived coupling matrix |
| `lyapunov_guard` | Lyapunov stability monitor |
| supporting modules | Config, types, utilities |

### `scpn/`

Neuro-symbolic Petri net compiler and runtime.

| Module | Purpose |
| -------- | --------- |
| `compiler` | SCPN Petri net → SNN compilation |
| `contracts` | Formal verification contracts |
| `controller` | SCPN-based control dispatch |
| `safety_interlocks` | Safety interlock logic |
| `artifact` | Build artifact management |
| `structure` | Network structure definitions |
| supporting modules | Init, types, utilities |

### `io/`

Data I/O and archival.

| Module | Purpose |
| -------- | --------- |
| `imas_connector` | IMAS IDS read/write |
| `tokamak_archive` | Multi-machine shot archive (DIII-D, JET, KSTAR) |
| `logging_config` | Structured logging |
| supporting modules | Format converters, utilities |

### Other Python Subsystems

| Subsystem | Key Modules |
| ----------- | ------------- |
| `diagnostics/` | Forward models, synthetic sensors, tomography |
| `engineering/` | Balance of plant, CAD raytrace, thermal hydraulics |
| `nuclear/` | Blanket neutronics, PWI erosion, tritium breeding |
| `hpc/` | C++ solver bridge, HPC types |
| `ui/` | Streamlit dashboard, dashboard generator/launcher |
| `integrations/` | TORAX adapter that runs the solver in its own process |
| `studio/` | Manifest, verbs and evidence exactness for the Studio federation |

## Rust Workspace

```text
scpn-fusion-rs/crates/
├── fusion-core/        Grad-Shafranov solver, vacuum field
├── fusion-control/     PID controller, flight-sim kernel
├── fusion-diagnostics/ Synthetic diagnostic forward models
├── fusion-engineering/  Engineering subsystems
├── fusion-gpu/         WGPU compute shaders (gs_solver.wgsl)
├── fusion-math/        Linear algebra, interpolation
├── fusion-ml/          Surrogate model inference
├── fusion-nuclear/     Blanket neutronics, tritium breeding
├── fusion-phase/       Kuramoto-Sakaguchi and multi-layer phase-dynamics kernels
├── fusion-physics/     MHD stability, scaling laws
├── fusion-polyglot/    Native Grad-Shafranov reference solver for polyglot validation
├── fusion-python/      PyO3 Python ↔ Rust bridge (maturin)
└── fusion-types/       Shared types and configs
```

The package installs and runs without the extension: the dispatched kernels then
use their NumPy implementation. Some exports have no Python twin;
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) names them. The PyO3 bridge
(`fusion-python`) exposes the Rust kernels to Python with zero-copy
NumPy array interop.

## Data Flow

```text
Python API  ──►  Rust Engine (PyO3)  ──►  WGPU compute shaders
    │                  │
    │                  ├──►  PID controller kernel (sub-µs latency)
    │                  │
    ▼                  ▼
Neural surrogates    Validation pipeline
(JAX/NumPy)         (FreeGS, TORAX, SPARC parity)
    │
    ├──►  GK three-path (native / TGLF / GENE / GS2 / CGYRO / QuaLiKiz)
    │
    ├──►  Phase dynamics (Kuramoto UPDE ↔ plasma K_nm)
    │
    ▼
IMAS connector  ──►  Tokamak data archive (DIII-D, JET, KSTAR)
```

## Build Targets

| Target | Command |
| -------- | --------- |
| Python package | `pip install -e ".[dev]"` |
| Rust workspace | `cd scpn-fusion-rs && cargo build --release` |
| Python ↔ Rust bridge | `cd scpn-fusion-rs/crates/fusion-python && maturin develop --release` |
| Tests (Python) | `pytest tests/ -v` |
| Tests (Rust) | `cd scpn-fusion-rs && cargo test` |
| Preflight gate | `python tools/run_python_preflight.py` |
| Docs | `make docs-serve` |
| Validation suite | `python validation/full_validation_pipeline.py` |
