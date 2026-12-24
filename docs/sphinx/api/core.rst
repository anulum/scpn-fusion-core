==================================
:mod:`scpn_fusion.core` -- Physics
==================================

The core subpackage contains the plasma physics engines: equilibrium
solvers, transport models, stability analysers, turbulence surrogates,
heating models, and geometry tools.

Equilibrium Solver
-------------------

.. automodule:: scpn_fusion.core.fusion_kernel
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

Checked Flux and Current Diagnostics
------------------------------------

These functions measure the existing centred Grad-Shafranov stencil and its
signed toroidal current. Invalid support and nonfinite arithmetic are refused;
finite diagnostic values alone do not establish equilibrium acceptance.

.. automodule:: scpn_fusion.core.gs_flux_diagnostics
   :members:
   :no-index:

FRC Rigid-Rotor Equilibrium
----------------------------

.. automodule:: scpn_fusion.core.frc_rigid_rotor
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

Free-Boundary Kernel Adapters
------------------------------

.. automodule:: scpn_fusion.core.fusion_kernel_free_boundary
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_free_boundary_mixin
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_coilset_config
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

Fusion Kernel Solver Runtime
-----------------------------

.. automodule:: scpn_fusion.core.fusion_kernel_numerics
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_iterative_solver
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_newton_solver
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_newton_runtime
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.fusion_kernel_solver_runtime
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

GEQDSK I/O
------------

.. automodule:: scpn_fusion.core.eqdsk
   :members:
   :undoc-members:
   :show-inheritance:

Force Balance
--------------

.. automodule:: scpn_fusion.core.force_balance
   :members:
   :undoc-members:
   :show-inheritance:

Compact Reactor Optimiser
--------------------------

.. automodule:: scpn_fusion.core.compact_reactor_optimizer
   :members:
   :undoc-members:
   :show-inheritance:

Global Design Scanner
----------------------

.. automodule:: scpn_fusion.core.global_design_scanner
   :members:
   :undoc-members:
   :show-inheritance:

Integrated Transport Solver
-----------------------------

.. automodule:: scpn_fusion.core.integrated_transport_solver
   :members:
   :undoc-members:
   :show-inheritance:

RF Heating
-----------

.. automodule:: scpn_fusion.core.rf_heating
   :members:
   :undoc-members:
   :show-inheritance:

MHD Sawtooth
--------------

.. automodule:: scpn_fusion.core.mhd_sawtooth
   :members:
   :undoc-members:
   :show-inheritance:

Hall-MHD Discovery
--------------------

.. automodule:: scpn_fusion.core.hall_mhd_discovery
   :members:
   :undoc-members:
   :show-inheritance:

Stability Analyser
--------------------

.. automodule:: scpn_fusion.core.stability_analyzer
   :members:
   :undoc-members:
   :show-inheritance:

MHD Stability Criteria
-----------------------

.. automodule:: scpn_fusion.core.stability_mhd
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.core.stability_mhd_extended
   :members:
   :undoc-members:
   :show-inheritance:

Runaway Electron Dynamics
--------------------------

.. automodule:: scpn_fusion.core.runaway_electrons
   :members:
   :undoc-members:
   :show-inheritance:

Full Runaway Kinetic Grid and Coefficients
------------------------------------------

.. automodule:: scpn_fusion.core.runaway_kinetic_grid
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.core.runaway_kinetic_coefficients
   :members:
   :undoc-members:
   :show-inheritance:

Full Runaway Kinetic Operator and Solver
----------------------------------------

.. automodule:: scpn_fusion.core.runaway_kinetic_operator
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.core.runaway_kinetic_solver
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: scpn_fusion.core.runaway_kinetic_diagnostics
   :members:
   :undoc-members:
   :show-inheritance:

Neural Equilibrium
--------------------

.. automodule:: scpn_fusion.core.neural_equilibrium
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Runtime
----------------------------

.. automodule:: scpn_fusion.core.deeponet_equilibrium
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Solver Warm Start
--------------------------------------

.. automodule:: scpn_fusion.core.deeponet_solver_warm_start
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Training Mathematics
------------------------------------------

.. automodule:: scpn_fusion.core.deeponet_training
   :members:
   :undoc-members:
   :show-inheritance:

Equilibrium DeepONet Training Contracts
----------------------------------------

.. automodule:: scpn_fusion.core.deeponet_training_contracts
   :members:
   :undoc-members:
   :show-inheritance:

Neural Transport
------------------

.. automodule:: scpn_fusion.core.neural_transport
   :members:
   :undoc-members:
   :show-inheritance:

FNO Turbulence Suppressor
---------------------------

.. automodule:: scpn_fusion.core.fno_turbulence_suppressor
   :members:
   :undoc-members:
   :show-inheritance:

FNO Training
--------------

.. automodule:: scpn_fusion.core.fno_training
   :members:
   :undoc-members:
   :show-inheritance:

Turbulence Oracle
-------------------

.. automodule:: scpn_fusion.core.turbulence_oracle
   :members:
   :undoc-members:
   :show-inheritance:

Fusion Ignition Simulator
----------------------------

.. automodule:: scpn_fusion.core.fusion_ignition_sim
   :members:
   :undoc-members:
   :show-inheritance:

Divertor Thermal Simulation
------------------------------

.. automodule:: scpn_fusion.core.divertor_thermal_sim
   :members:
   :undoc-members:
   :show-inheritance:

Sandpile Fusion Reactor
--------------------------

.. automodule:: scpn_fusion.core.sandpile_fusion_reactor
   :members:
   :undoc-members:
   :show-inheritance:

Warm Dense Matter Engine
--------------------------

.. automodule:: scpn_fusion.core.wdm_engine
   :members:
   :undoc-members:
   :show-inheritance:

Uncertainty Quantification
----------------------------

.. automodule:: scpn_fusion.core.uncertainty
   :members:
   :undoc-members:
   :show-inheritance:

Geometry 3D
-------------

.. automodule:: scpn_fusion.core.geometry_3d
   :members:
   :undoc-members:
   :show-inheritance:

3D Equilibrium
----------------

.. automodule:: scpn_fusion.core.equilibrium_3d
   :members:
   :undoc-members:
   :show-inheritance:

3D Field-Line Tracing
-----------------------

.. automodule:: scpn_fusion.core.fieldline_3d
   :members:
   :undoc-members:
   :show-inheritance:

GPU Runtime Bridge
--------------------

Declared JAX model precision
----------------------------

JAX precision is selected by the application before array creation and tracing,
for example with ``JAX_ENABLE_X64=1`` at process startup. Importing the core
package or its JAX modules does not change that setting.

The GPU bridge, transport primitives, traceable control model, nonlinear
gyrokinetic model and no-rotation FRC observables explicitly require binary64
real components (complex128 for gyrokinetic distributions). If X64 support is
disabled, their JAX paths raise ``JaxPrecisionRefusal`` before model work.
They neither enable X64 nor silently substitute a NumPy execution. Existing
explicit NumPy paths and missing-dependency policies remain separately declared.
This requirement belongs to those models; it does not prescribe a dtype for
other JAX models. A float64 host conversion cannot qualify float32 computation.

.. automodule:: scpn_fusion.core.jax_precision
   :members:
   :show-inheritance:
   :no-index:

.. automodule:: scpn_fusion.core.gpu_runtime
   :members:
   :undoc-members:
   :show-inheritance:

Gyro-Swin Surrogate
----------------------

.. automodule:: scpn_fusion.core.gyro_swin_surrogate
   :members:
   :undoc-members:
   :show-inheritance:

Heat ML Shadow Surrogate
---------------------------

.. automodule:: scpn_fusion.core.heat_ml_shadow_surrogate
   :members:
   :undoc-members:
   :show-inheritance:

Rust Compatibility Layer
--------------------------

.. automodule:: scpn_fusion.core._rust_compat
   :members:
   :undoc-members:
   :show-inheritance:

Research Bridges
------------------

.. automodule:: scpn_fusion.core.quantum_bridge
   :members:
   :undoc-members:
   :show-inheritance:

Current Diffusion
-------------------

.. automodule:: scpn_fusion.core.current_diffusion
   :members:
   :undoc-members:
   :show-inheritance:

Physical Case and Full Multigrid Contracts
------------------------------------------

The shared thirteen-field TOML case and strict NumPy/Rust full-solve admission,
geometry, output ownership and errors are specified in
`Numerical contracts <https://github.com/anulum/scpn-fusion-core/blob/main/docs/NUMERICAL_CONTRACTS.md>`_.

.. automodule:: scpn_fusion.core.physical_case
   :members:

.. automodule:: scpn_fusion.core.multigrid_solve
   :members:

Current Drive Sources
-----------------------

.. automodule:: scpn_fusion.core.current_drive
   :members:
   :undoc-members:
   :show-inheritance:

Sawtooth Dynamics
-------------------

.. automodule:: scpn_fusion.core.sawtooth
   :members:
   :undoc-members:
   :show-inheritance:

NTM Island Dynamics
---------------------

.. automodule:: scpn_fusion.core.ntm_dynamics
   :members:
   :undoc-members:
   :show-inheritance:

SOL Two-Point Model
---------------------

.. automodule:: scpn_fusion.core.sol_model
   :members:
   :undoc-members:
   :show-inheritance:

Rust native owner checkpoints
-----------------------------

The native FusionKernel and Python PyFusionKernel expose snapshot_state and
restore_state. A snapshot retains the complete original configuration, grid,
plasma fields and optional topology/field presence, external source profiles,
particle feedback and method selection. Original numerical algorithms and
stopping limits are unchanged.

Each token belongs to the exact kernel that issued it. Another instance with
identical configuration cannot restore it. Tokens have no public constructor,
state setters, byte decoder or detached installation authority. Restoration
performs no numerical solve or normalisation. It preserves raw state and
method selection, without granting equilibrium or physical acceptance.

PyO3 copying releases the Python interpreter while native ownership remains
borrowed. Snapshot allocation still needs an explicit caller resource budget
and supervisor. These tokens restore the native kernel only. Python transport,
wall models, profiles and RNG state require their respective owner checkpoints.
A token does not add arbitrary mapped-current capability or qualify source,
model, units or coupled physical operation.
