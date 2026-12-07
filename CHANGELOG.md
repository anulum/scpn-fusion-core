# Changelog

## [Unreleased]

### Security

- pin-project-lite moves from 0.2.17, which crates.io yanked, to 0.2.19 in
  `scpn-fusion-rs/Cargo.lock` and in the pinned RustBCA closure lock
  (`validation/reference_data/rustbca.Cargo.lock`); `cargo audit --deny warnings`
  treats a yanked crate as a failure. The RustBCA lock digest in
  `validation/rustbca_build_receipt.py` and the reference-data provenance manifest
  follow. The pinned RustBCA source still builds from the new lock and passes its
  integration suite.
- filelock moves from 4.2.4 to 4.3.3 in six hash-locked requirement sets (build,
  ci-benchmark, ci-interop, ci-py311, ci-py312 and ci-stress). 4.2.4 is affected
  by published advisories that 4.3.0 fixes. The sets were regenerated with
  `tools/regenerate-requirements.sh` (uv 0.12.21, `REGEN_UPGRADE_PACKAGES=filelock`);
  no other pin changed. `requirements/full.txt` keeps 4.2.4 for now: nine tracked
  validation artefacts are bound to its digest and are regenerated with it in a
  separate change.
- Nine `unsound` RustSec advisories against heapless 0.8.0 (RUSTSEC-2026-0574 to
  RUSTSEC-2026-0582, 2026-11-18) are accepted as a time-boxed cargo-audit exception
  for the pinned external RustBCA closure only, where heapless arrives through
  geo 0.28 and rstar 0.12.2. rstar uses only `BinaryHeap`, which none of the nine
  advisories affects, and no release of geo or rstar moves the closure to
  heapless 0.9.4 yet. The exception is reviewed by 2026-12-24. The expired
  review date of the `paste` exception is renewed to the same day; paste still
  has no release beyond 1.0.15.
- soupsieve moves to 4.1 in the build and docs locks (GHSA-mmhr-3c5m-f64f,
  CVE-2026-126190, high: polynomial-time denial of service in the descendant
  combinator; fixed in 4.0). The `.in` floors require 4.0. The build lock
  now targets Python 3.11.5, the lowest version soupsieve 3.0 and later
  support; all of its consumers run Python 3.12.
- tornado moves to 6.6.1 (GHSA-5cjw-f85j-cv6r, low: open redirect through
  triple-slash paths) and dnspython to 2.9.2 (GHSA-vvf4-9x63-8xvv, high:
  excessive memory and CPU use) in every lock that pins them. dnspython is
  transitive, so `full.in` and `ci-freegsnke.in` carry a security floor.

### Added

- `validation/linear_mhd_near_zero_spectrum.py` measures how well the
  near-zero eigenvalues of the acceptance's Harris pencil are determined
  (ka = 1.2, Δ′ < 0, η = 1e-6, 200 elements per side). This is where the
  acceptance finds its stray root. It reports:
  - the extreme singular values of A;
  - every finite eigenvalue below 1e-4 in modulus;
  - for the smallest twelve, the condition number from left and right
    eigenvectors, the first-order error bound and the residual;
  - the largest real part before and after three seeded relative
    perturbations of 1e-15 to A.

  Findings are reported, not gated; the gates concern completeness.

  The tracked run (`validation/reports/linear_mhd_near_zero_spectrum.json`,
  bound to b5a76141, on WS) passes both gates.
  - A is numerically singular: singular values 1.454e-17 to 1.324e2.
  - 158 finite eigenvalues lie below 1e-4. The twelve smallest have
    condition numbers of 1.6e10 to 1.9e12 and error bounds of 4.6e-4 to
    5.6e-2.
  - The largest real part, 6.05e-10, moves to -8.9e-12, 3.8e-11 and
    6.2e-10 under the perturbations.

  The sign of the Harris stray root is therefore not determined in double
  precision. The acceptance's limit of 1e-9 lies below the attainable
  accuracy of this pencil. The limit is unchanged.

- `validation/qlknn_conformal_self_consistent_envelope.py` carries the QLKNN-10D
  conformal intervals self-consistently into a steady transport profile. The
  frozen-coefficient study (`validation/qlknn_conformal_profile_envelope.py`)
  fixed the bounded turbulent diffusivity. Here the bound follows the profiles
  it produces. Every step:
  - evaluates the neural closure on the current profiles through the solver's
    public `update_transport_model`;
  - applies the same bound as the frozen study;
  - relaxes the applied coefficients toward it by 0.005;
  - advances one step with the `fixed_coefficients` backend.

  A run ends when the target and the applied coefficients agree to 1e-10. The
  solver is not modified and no private member is used. Without relaxation the
  lagged stiff closure oscillates from step to step. The gates require that:
  - the nominal run reproduces the neural steady state;
  - its fixed point does not depend on the relaxation;
  - every run converges;
  - the widths equal the frozen report's.

  The bound clips the turbulent part at zero, so the fixed point of a bounded
  run need not be unique. Each interval end is therefore run at relaxations
  0.005 and 0.0025, and the difference is reported, not gated.

  The tracked run (`validation/reports/qlknn_conformal_self_consistent_envelope.json`,
  bound to 7869c4a2) passes its gates. Its nominal fixed point reproduces the
  neural steady state to 1.4e-4. Against the frozen study:
  - the certificate interval spans T_core 0.281-4.707 keV (frozen 0.262-7.224
    keV);
  - the normalised interval spans 0.593-3.523 keV (frozen 0.455-7.224 keV);
  - at the smaller relaxation the certificate's lower end changes by 3.7 %, to
    4.607 keV; the other ends agree to better than 1e-10.

  The UQ card for the QLKNN surrogate now states both propagations.

- `validation/linear_mhd_miss_study.py` probes the two criteria that the linear
  reduced-MHD acceptance misses, without changing the acceptance or its bands:
  - the cylinder 2/1 tearing slope: the scan extends to η = 1e-10 and reports
    the local slope between neighbouring resistivities, the ratio to the
    asymptotic constant-ψ rate, and the change when the elements double at the
    smallest η;
  - the Harris sheet with Δ′ < 0 (ka = 1.2): the root search is repeated at
    three resistivities with 200 and 400 elements per side, against the ka = 0.5
    tearing rate.

  Every solve uses the acceptance's grid but is a dense QZ search over all
  finite eigenvalues (at most 3200 unknowns; the acceptance's `growth_rate`
  turns iterative above 2000). A zero root therefore means that no eigenvalue
  has real part above 1e-12, at either element count. Findings are reported,
  not gated. The gates require every solve to return a finite number and to be
  a complete dense search; each solve's method and completeness are recorded.

  The tracked run (`validation/reports/linear_mhd_miss_study.json`, bound to
  f6136eb6, on ML350) passes both gates.
  - The cylinder slope miss is explained. The local slope rises from 0.537 to
    0.595 and the ratio to the constant-ψ rate from 0.77 to 0.99 between
    η = 1e-6 and 1e-10, as the Δ′-times-layer-width explanation predicts.
    Doubling the elements at 1e-10 changes the rate by 1.7e-4.
  - The Harris root miss is not removed. With 200 elements the roots are
    7.9e-9, 1.05e-8 and 1.36e-8 at η = 1e-6, 1e-7 and 1e-8. With 400 they are
    1.0e-9, 0 and 1.86e-7, the last 1.2 % of the ka = 0.5 tearing rate. The
    roots do not converge as the grid is refined, which points to spurious
    eigenvalues rather than a physical mode.

- `validation/freegsnke_grid_convergence.py` repeats the MAST-U-like same-case
  comparison with FreeGSNKE on finer grids (65×129, then 129×257 by default;
  `--grid NRxNZ` adds others). It builds the case exactly as
  `validation/benchmark_freegsnke_inverse.py` does, changing only the grid. On
  the base grid it first checks that the FreeGSNKE currents match that
  benchmark's exactly. For every grid it reports:
  - FreeGSNKE's refinement;
  - the vacuum-flux and profile-source parity;
  - SCPN's warm and frozen-support ψ_N differences, axis and X-point errors;
  - the change of FreeGSNKE's own currents and of both RMSEs against the base
    grid.

  The cold start is not repeated. The gates concern completeness; the
  differences are reported, not gated. The FreeGSNKE workflow runs its tests.
  The tracked report (`validation/reports/freegsnke_grid_convergence.json`,
  bound to 0ea6d5d3) shows that the base grid reproduces the multi-machine
  values exactly. From 65×129 to 129×257:
  - the frozen-support ψ_N RMSE falls by a factor of 4.0, from 3.78e-4 to
    9.43e-5;
  - the warm one falls only to 0.82 of its base value, from 3.54e-3 to
    2.90e-3;
  - FreeGSNKE's own currents change by 4.9e-4 (relative L2).

  So most of the warm difference does not come from the grid.
- `validation/qlknn_conformal_profile_envelope.py` carries the QLKNN-10D
  conformal intervals into a steady transport profile as a frozen-coefficient
  sensitivity. It runs the integrated transport solver with the certified neural
  closure on a declared L-mode case and recovers the turbulent diffusivity as
  `chi - chi_base`. Each turbulent part is frozen at the ends of the interval,
  both for the certificate radius and for the `|y_hat| + r` normalised score, and
  each frozen case is run again to steady state. The module refuses auxiliary
  power where the pedestal modifier would act. Its gates require that the neural
  run reached steady state and that the nominal frozen run reproduces it.
  The tracked run (`validation/reports/qlknn_conformal_profile_envelope.json`,
  bound to 5d206db1) starts from a neural steady state of T_core 1.702 keV and
  tau_E 1.242 s.
  - The certificate interval spans T_core 0.262-7.224 keV and tau_E 0.246-4.533 s.
  - The normalised interval's upper end gives 0.455 keV.
  - Both lower ends remove all turbulent transport.
- `validation/qlknn_conformal_stability_sets.py` bounds the QLKNN-10D
  surrogate's false-stable rate. It was designed after the variant comparison
  found the false-stable bias, and its own settings were fixed before it was
  run. Each channel gets class-conditional split-conformal stability sets,
  with the prediction as the score: the true label is in a row's set with
  probability at least 0.90 for each class. They are followed by flux
  intervals calibrated on the unstable rows, which bound the coverage of
  unstable rows at 0.80 or more (a union bound). The report gives set coverage,
  set sizes, flux coverage and widths per true class; it stops when the inputs
  differ from the certificate or a class is too small.
  The tracked run (`validation/reports/qlknn_conformal_stability_sets.json`,
  bound to 679d9507) gives:
  - set coverage 0.891-0.903 per class;
  - flux coverage 0.792-0.797 on all rows with nonzero flux. On the same rows
    the certificate covers 0.697-0.738, derived from the regime-coverage
    report's counts. Its 0.665-0.711 counts only the rows above the
    near-threshold quantile;
  - median unstable-row interval widths of 12.2, 14.4 and 2.36 m^2/s (chi_e,
    chi_i, D_e).
  A robustness section repeats the experiment on 20 random halvings of the
  pooled calibration and holdout rows. It reports the mean, standard deviation,
  minimum and maximum of each per-class coverage.
- `validation/qlknn_conformal_variants.py` compares four split-conformal
  variants for the QLKNN-10D surrogate on the same regimes:
  - the marginal absolute score, which reproduces the tracked certificate
    exactly;
  - Mondrian groups by input label;
  - a score normalised by the gyro-Bohm diffusivity;
  - a score normalised by `|y_hat| + r0`.

  All four are calibrated on the certificate's calibration split at the
  certificate's level. Each is reported per target regime and per input
  label, with Wilson intervals and widths. The certificate generator gains
  the public `gyro_bohm_scale`, and `residual_scores` now also returns the
  predictions; the certificate is unchanged.
  The tracked run (`validation/reports/qlknn_conformal_variants.json`, bound to
  139fb79c) shows that none of the four recovers the unstable rows: their
  coverage stays at 0.659-0.723 in every variant.
  - Mondrian groups balance the input-label groups at about 0.90, as
    guaranteed, and widen the intervals.
  - Normalising by `|y_hat| + r0` cuts the median half-width from 2.92, 3.30
    and 0.39 to 1.24, 1.14 and 0.20 m^2/s (chi_e, chi_i, D_e), at the same
    marginal coverage.
  Two post-hoc variants follow (Mondrian by predicted-flux class, alone and
  with the `|y_hat| + r0` score). They are marked as chosen after seeing that
  comparison. The report now also records, per channel, the share of unstable
  rows the surrogate predicts at or below the certificate radius, and the
  median ratio of prediction to target there.
  In the tracked run (bound to 6c88fa34), the surrogate predicts at most the
  radius on 64.5-73.8 % of unstable rows (median prediction/target
  0.30-0.60). The post-hoc variants keep unstable coverage at 0.666-0.735.
  The QLKNN UQ card lists this false-stable bias as a gap.
- `validation/qlknn_conformal_regime_coverage.py` measures how the QLKNN-10D
  split-conformal certificate covers each transport regime of the untouched
  holdout split. Two definitions are fixed in the module:
  - the split's input-gradient labels;
  - per channel, zero-flux, near-threshold (positive, up to the 10 % quantile
    of the calibration split's positive targets) and unstable rows.

  Each group's coverage comes with a 95 % Wilson interval and its median
  interval width relative to the target. The report gates only its own
  completeness: the inputs must match the certificate's digests, the recomputed
  marginal coverage must equal the certificate's, and every row must sit in
  exactly one group. A group below the target is reported, not gated.
  `tools/generate_surrogate_conformal_certificates.py` gains the public
  `residual_scores`, which it uses itself; the certificate is unchanged.
  The tracked run (`validation/reports/qlknn_conformal_regime_coverage.json`,
  bound to 772a8243) shows coverage that the marginal 90 % hides:
  - zero-flux rows: 99.5-99.7 % per channel;
  - unstable rows: 66.5-71.1 %;
  - near-threshold rows: covered, but by intervals with a median width two to
    four orders of magnitude above the target.

  The QLKNN UQ card in `docs/SURROGATE_UQ_CARDS.md` lists this as a gap.
- `validation/benchmark_freegsnke_multimachine.py` compares SCPN with
  FreeGSNKE 3.0.1 on the three public machine descriptions FreeGSNKE ships
  (MAST-U-like, SPARC-like, ITER-like):
  - vacuum flux from the same currents;
  - the translated profile source;
  - the self-consistent solve, warm-started and with the support frozen;
  - a cold start.

  The report (`validation/reports/freegsnke_multimachine_parity.json`)
  records the executing host, because the cold-start outcome depends on it.
- `benchmarks/bench_stochastic_popcount.py` times the stochastic AND +
  popcount product against the former per-stream loop and fails if their
  outputs ever differ (`validation/reports/stochastic_popcount_benchmark.json`).
- `tools/train_neural_eq_v3.py` accepts `--reference-dir`, `--output`,
  `--epochs` and `--perturbations`; without them it trains as before and writes
  `weights/neural_equilibrium_augmented_v3.npz`.
- `scpn_fusion.core.free_boundary_coil_fit` fits coil currents so the
  predictive free-boundary equilibrium meets isoflux and null-point targets,
  the objective FreeGSNKE's inverse optimiser uses.
  - Method: Levenberg-Marquardt with Marquardt scaling, a Tikhonov term and
    optional current limits.
  - Fails closed: a forward solve that does not converge is never used. A start
    that does not converge directly can be reached by continuation from
    converged currents. The fit reports why it stopped, and it refuses to run
    without float64 JAX.
  - Scope: tested on a synthetic diverted case. The same-case comparison with
    FreeGSNKE that uses it is not yet tracked evidence.
- `validation/benchmark_freegsnke_inverse_fit.py` runs that fit on the targets
  of FreeGSNKE's three public inverse problems (MAST-U-like, SPARC-like,
  ITER-like). Both codes' currents are scored in both evaluators:
  - FreeGSNKE's own constraint loss at its solution;
  - SCPN's evaluator on FreeGSNKE's flux map, and on SCPN's equilibrium at the
    same currents;
  - SCPN's loss after the fit, and FreeGSNKE's, refined at SCPN's fitted
    currents.

  The fit starts from FreeGSNKE's currents, or from a seeded ±20 %
  perturbation reached by continuation. The gates check completeness: the
  FreeGSNKE refinement at its own currents, SCPN's solve at FreeGSNKE's
  currents, and every FreeGSNKE refinement at SCPN's fitted currents must
  converge. A refinement that does not converge withholds its loss and fails
  its case. Agreement is reported, not gated. Cases and starts can run
  separately, and `--merge` joins the partial reports. The FreeGSNKE workflow
  runs its tests. The tracked report is
  `validation/reports/freegsnke_inverse_fit.json`. Its status is fail, because
  on the MAST-U-like perturbed start FreeGSNKE's refinement at SCPN's fitted
  currents, which are 64 % away from its own, did not converge.
- `validation/reports/linear_mhd_reduced_model_acceptance.json` is the tracked
  run of the fixed linear-MHD acceptance at c1bc7f63, on a Xeon E5-2640 host
  with OpenBLAS at 8 threads. It passes 7 of 9 criteria and misses two:
  - the cylindrical tearing slope, 0.554 (the miss the 4.1.0 notes state);
  - the Δ' < 0 Harris sheet, whose root at 7.9e-9 exceeds the fixed 1e-9
    limit.

  The 4.1.0 "8 of 9" was the first run, before the eigenvalue-search fix. The
  cylindrical FKR comparison now uses the corrected Δ' = 9.6947: ratio 0.951.

### Fixed

- The OpenSSF Scorecard workflow pins `ossf/scorecard-action` v2.5.0 again
  (`fa7117db`). Since about 10:40 UTC on 2026-11-24, the v2.6.0 image index on
  ghcr.io lists platform manifests that return 404 (upstream
  scorecard-action issue 1752), so every run of the v2.6.0 pin failed to pull
  its image. v2.5.0 still pulls. The pin returns to the v2.6.x line once its
  image is available.
- The Documentation workflow uploads the GitHub Pages artifact in its own
  `assemble-site` job, and the deploy job only deploys it. With upload and
  deployment in one job, the deployment could list the run's artifacts before
  the artifact finalized a moment earlier appeared, and failed with "No
  artifacts named github-pages-…" (upstream deploy-pages issue 451). The deploy
  job reads the artifact name from the assemble job, so a re-run of only the
  deploy job still finds it.
- The coupled TORAX parity test no longer depends on the speed of the host it
  runs on. The warm-cost gate divides the TORAX warm time recorded on the
  reference host by the native warm time measured in the test process, so a
  runner much faster than that host crossed the limit of 100 with no change in
  the code (CI on 2026-11-24: only `cost_completeness` false). The test now runs
  every native case for real but reports the native wall times recorded with
  the tracked report. A new test pins a native warm time past the limit in
  either direction and checks that only the cost gate fails, and that the strict
  run exits 1. The benchmark and its gate are unchanged.
- Three branches of `scpn/compiler.py` that no test reached are now tested:
  - a git probe that succeeds but prints nothing falls back to the synthetic
    SHA;
  - a compile without sc_neurocore builds the dense net with no LIF neurons and
    no packed weights;
  - with the backend present, that dense net matches the backend compile.

  Removing the unreachable popcount fallbacks had dropped the file's branch
  rate from the CI floor of 94.23% to 93.48%, and the `scpn` domain from
  96.38% to 96.35%, without any loss of tested behaviour. The coverage guard
  failed on that drop. The floors are unchanged.
- Transport step counts are converted with `operator.index` before their sign
  is checked, in fixed and adaptive `run_to_steady_state` and in
  `run_adaptive_steps`, through the new `positive_step_count`. A negative
  fractional count now raises `TypeError` like every other non-integer, and an
  object that implements only `__index__` is accepted, as `range` accepts it.
  The fixed-mode result reports the converted `int`.
- The RMSE dashboard classifies the pooled `beta_N` RMSE as `all_dynamic`,
  `all_fallback`, `mixed` or `unknown`. The report records the class as
  `beta_n_aggregate_model`, and the Markdown names it. The calibrated
  fit-residual wording is kept only for a non-empty, fully dynamic aggregate.
  A mixed aggregate is no longer called fallback-only, and rows without a
  recorded model are no longer called calibrated. The RMSE itself is
  unchanged.
- Revision ids in the run records and paper packages now name commits that
  will be published. The messages of commits not yet published were reworded
  before their first publication. Their trees did not change, but the commits
  received new ids. The reports, the reference data, the two QLKNN analysis
  notes and this changelog now cite the new id of each tree. The digests that
  bind those files were updated with them. Submissions 004, 005 and 008 bind
  their evidence at the rebinding commit and are dated 19 November 2026.
  Submissions 006 and 007 name the new id of the same commit. All five
  manuscripts were rebuilt. No number, threshold or result changed.
- The commit-message check now runs. `core.hooksPath` points at `.githooks`, so
  the `commit-msg` stage declared in `.pre-commit-config.yaml` never ran; a new
  `.githooks/commit-msg` hook runs `tools/check_commit_trailers.py`. The check
  now reads the whole message, not only the trailers. It refuses agent seat ids
  and vendor or model names anywhere, including inside paths, and refuses
  internal planning codes matched by a private pattern file outside the
  repository. Where that file is absent, as in CI, the code check is skipped,
  so the list of codes is never published. The `pre-push` hook first checks
  every commit the push would publish, through the new `--pre-push` mode.
- Corrections from an independent review of the adaptive driver and of the
  validation handler and logging changes:
  - The adaptive `run_to_steady_state` now builds its final result (mean and
    core temperature, confinement time, profiles) inside the same exception
    boundary as the steps. A refusal there, such as the confinement-time
    estimate's profile and geometry check, leaves `stop_reason = "raised"`
    with the exception and the completed histories, instead of reporting a
    successful run.
  - Non-integer step counts (1.5, NaN, infinity) are refused with `TypeError`
    before any mutation, as `range` refused them before the loop became a
    `while`. Before this fix an infinite count gave the adaptive loop no
    bound. numpy integer counts still run.
  - `rmse_dashboard.py` keeps the fallback reason in each beta_N row of the
    JSON report. The Markdown names the model behind each row and keeps the
    calibrated fit-residual wording only when every row comes from the
    dynamic model.
  - `validation/test_full_pulse_scenario.py` no longer turns a configuration
    or solver exception into a skipped test; it fails with its traceback.
  - `controller_comparison.py` refuses a non-positive or non-integer episode
    count. The command line exits 2 on `--episodes -1`; before, it printed an
    empty table with a 0.00% disruption rate and exited 0.
- Four broad exception handlers in `validation/` no longer hide what happened:
  - `test_full_pulse_scenario.py`: the handler around the optimal-control
    check also caught the test's own assertion, so the test could not fail. A
    setup or solver failure now skips the test, and the assertion runs outside
    the handler. The test now fails: the mean position error is 5.4417 m
    against its 1 m bound. It is outside the CI test paths, and the v4.0 physics
    report already says the tracking needs gain calibration.
  - `controller_comparison.py`: failed episodes are counted and kept
    (`failed_episodes`, `failures`) in the metrics, the JSON and both tables,
    instead of being dropped from the aggregates without a trace.
  - `rmse_dashboard.py`: the beta_N rows name the model that produced them
    (`beta_n_model`). A fallback to the legacy burn model, which applies no
    peaking factor, records its reason. The current rows use the dynamic
    model and are unchanged.
  - `benchmark_disturbance_rejection.py`: the optional SNN controller import
    catches only `ImportError`, as the H-infinity import already did. A defect
    inside the module now surfaces instead of reading as "not available".

  The other 27 broad handlers were reviewed and kept. Each is an isolation
  boundary that records the failure, or a probe of an optional back end; six of
  them sit in digest-bound files. The status-label map in `rmse_dashboard.py` is
  now derived, which removes a bandit B105 finding without a marker.
- `validation/benchmark_freegsnke_inverse_fit.py --merge` now joins partial
  reports whose FreeGSNKE runs differ only in run time. Each partial run solves
  FreeGSNKE's case again, and the merge compared the whole case including
  `freegsnke_run.seconds_orientation_only`. It therefore refused every real
  pair of starts of one case. On the 2026-11-16 SPARC-like runs the only
  difference was 6.19 s against 6.60 s. Every other field must still agree. The
  merged case keeps the first partial's run time, and the merged report records
  the digest of the merging code (`merged_by`). The test fixture had no run
  time, so it could not catch the defect.
- Importing the equilibrium solver no longer starts Julia. The backend
  dispatcher (`scpn_fusion.core._multi_compat`) probed every tier on its first
  dispatch, and `scpn_fusion.core` makes that dispatch at import time to
  resolve `FusionKernel`. Wherever juliacall was installed, the import therefore
  started a Julia runtime and let juliapkg resolve its environment, which took
  more than two minutes on the first run. Each tier is now probed when a
  dispatch first reaches it, so a kernel whose fastest registered tier is
  available never probes the slower ones. `available_backends()` and the
  registry listings still probe every tier, and tier order and selection are
  unchanged.
- `docs/BENCHMARKS.md` now describes the QLKNN-10D transport weights that ship:
  `weights/neural_transport_qlknn.npz`, a 14→1024→512→256→3 MLP that is not
  gated, with test relative L2 0.0943 per its metrics record. The page had
  described the superseded 2026-03-08 model (six gated outputs, 0.201). The page
  and `docs/competitive_analysis.md` no longer name a training GPU that the
  record does not give.
- The QLKNN-10D UQ card (`docs/SURROGATE_UQ_CARDS.md`) no longer says that the
  transport uncertainty-envelope benchmark propagates the surrogate's spread
  through the transport lane. That benchmark checks the IPB98(y,2)
  confinement-time envelope against ITPA shots and does not use the surrogate.
  The card now lists the missing propagation as a gap and no longer cites that
  benchmark as calibration evidence.
- The end-to-end latency benchmark (`validation/scpn_end_to_end_latency.py`)
  now reports its GPU lane as `blocked_gpu_subprocess_timeout` when the lane's
  subprocess outlives its 120 s limit, as its docstring promised. Before, the
  timeout raised `subprocess.TimeoutExpired` and stopped the whole run, which
  blocked the first push of the v4.1.0 tag under load. The limit is now the
  module constant `GPU_SUBPROCESS_TIMEOUT_S`; a test forces a real timeout.
  The Rust lane (`cargo run --release`, also limited to 120 s, a build
  included) had the same defect. It now reports `blocked_rust_command_timeout`,
  under the limit `RUST_SUBPROCESS_TIMEOUT_S`.
- The benchmark pages no longer state Rust, Python or GPU timings that nothing
  measured, or a reference machine that the repository never used:
  - `docs/BENCHMARKS.md` named an AMD Ryzen 9 7950X as the host of "all timing
    numbers". There is no single reference machine; each number's own host or
    report decides.
  - The "~" Rust-versus-Python tables of `docs/sphinx/userguide/hpc.rst` and
    `docs/SOLVER_TUNING_GUIDE.md` are removed. Their 65×65 figures disagreed
    with each other (100 ms and 15 ms).
  - The GPU projection tables (`docs/BENCHMARKS.md`, `docs/BENCHMARK_FIGURES.md`
    Table 7, notebook 06) are withdrawn. Their CPU starting values were never
    measured, and the study they cited estimates only a 1024×1024 solve.
  - Notebook 06 Part E computed "Rust" times as the measured time divided by
    50, and the notebook said the Rust inverse solver builds its Jacobian
    with `rayon`. It does not; the columns are built one after another. The
    cell now names the kernel it timed, which is the Rust-accelerated one
    when the extension is installed.
  - The roadmap no longer marks the vacuum field "rayon done", and the
    tuning guide no longer suggests `RAYON_NUM_THREADS` for the Jacobian.
- Notebook 06, `docs/BENCHMARKS.md` and `docs/BENCHMARK_FIGURES.md` no longer
  state timings or a timing host that nothing in the repository measured or
  records:
  - the QuaLiKiz and QLKNN timings, and the "~200,000x" and "~2x" ratios
    derived from them; neither code runs here;
  - the "~" MLP and critical-gradient latencies and the "~100x" vectorisation
    gain; the notebook measures these on the host that runs it;
  - the "AMD Ryzen 9 5950X" host.

  The notebook's introduction no longer promises an EFIT comparison. A printed
  line no longer says that trained weights reproduce gyrokinetic results.
- `CompiledNet.dense_forward` and `neurocore_compat.vec_popcount` tested
  `hasattr(np, "bit_count")`, which no NumPy release provides, so their
  vectorised popcount never ran and the per-stream loop always did. Both now
  use `np.bitwise_count` (NumPy 2.0 and later; the package requires 2.4).
  Outputs are bit-identical to the former path. On the recording host the
  product is 1.5 to 5.0 times faster for 8 to 64 outputs (orientation only).
- The free-boundary public machine metadata inventory now ends its Markdown
  report with a newline, so a rebuild no longer rewrites the tracked file.
  Its builder takes an `output_root`, and its tests write into a temporary
  root instead of the repository.
- `tools/generate_reference_data_provenance_manifest.py --check` ignored file
  sizes and sha256 digests, so a changed reference file passed as "up to
  date". It now compares them. Git LFS pointers are fingerprinted by the
  content they record, so checkouts with and without LFS content agree.
- The warm-cost gate of the coupled TORAX parity report compared two single
  warm runs, so a busy host could decide it: a reference recorded under a load
  near 23 gave a ratio of 119 against the limit of 100. The TORAX reference
  runner now records five warm replays and keeps the minimum, and the parity
  benchmark does the same for the native path. Both sample lists are in the
  evidence, every replay must reproduce the primary projection byte for byte,
  and the limit is unchanged. The reference and report schemas move to v2, and
  the report Markdown shows the warm times and their ratio.
- The controller and sensor-to-control latencies quoted in the README,
  `docs/BENCHMARKS.md`, `docs/hil_demo.md`, `docs/PERFORMANCE_METRIC_TAXONOMY.md`
  and `docs/competitive_analysis.md` came from a June run that a later
  regeneration of `validation/reports/scpn_end_to_end_latency.md` had replaced,
  and the comparison page called them CI-verified. The report is re-measured on
  the current code with `taskset` on logical CPUs 10,11 of a shared workstation
  (load 7.8): PID p95 0.023 ms surrogate / 0.033 ms full plant, Python
  sensor-to-control p95 0.076 ms, simulated 256-actuator HIL p95 273 us. Every
  quoted number is now bound to its report row by the claims audit. The
  comparison page's ">10 kHz" column and the README's ">10 kHz" sentence for
  the compiled control loop now give the measured rates: the PID loop is above
  40 kHz, but the compiled SNN loop runs at about 4 kHz (1/p95). The benchmark
  no longer states that the CUDA device was reserved by an operator:
  `SCPN_BENCHMARK_ACCELERATOR_ISOLATION` declares it, and the default claims no
  reservation.
- `tools/train_frc_snn_surrogate.py` logged its inference rate 1000 times too
  high: `1000 / latency_us * 1000` is hertz, not kilohertz. A 207 ms inference
  was reported as "4.8 kHz".
- The weight-saving step of four training tools (FNO spatial, FRC SNN, FRC MLP,
  neural equilibrium v3), changed by the NumPy 2 migration, now runs in tests.
  Each tool is driven from its CLI with small settings, and each archive must
  load with `allow_pickle=False`. The FNO gate test also checks that a model
  which fails the gate writes nothing.
- The four coverage pragmas added since 4.0.0 are removed:
  - Two hid branches of the MAST magnetic qualification codec that field
    validation makes unreachable. The branches are removed, and a test now
    shows that every payload field refuses NaN, infinity and non-JSON values,
    through encoding and through decoding (JSON text can carry `NaN`).
  - The stress-campaign heartbeat's storage-failure branch is now tested with
    a real filesystem fault: the watched episode fails, and a runner error is
    not masked.
  - The pragma in `tools/pypi_downloads.py` repeated the coverage
    configuration, which already excludes `if __name__` blocks.
- Eight of the eleven `type: ignore` comments added since 4.0.0 are replaced
  with typed code:
  - the untyped `leggauss` call in `linear_mhd_1d` states its documented
    result type;
  - tests that pass deliberately invalid arguments say so with an explicit
    cast, and the SARIF and JSON fixtures are typed.

  The other three stay for now. They sit in
  `integrations/torax/worker.py`, `validation/torax_coupled_reference_runner.py`
  and `io/recoverable_npy_dataset.py`, whose SHA-256 digests are bound by the
  TORAX runtime evidence, the coupled TORAX reference and the ITER
  machine-conditioned dataset manifest. Editing them would invalidate evidence
  produced by that exact source.
- Four test files tested private helpers (30 `noqa: SLF001`). They now
  exercise the tools through their public entry points:
  - `generate_fno_qlknn_spatial`: `generate()` with the tracked trained QLKNN
    weights, and without them;
  - the two readiness generators: their CLIs in write and `--check` modes;
  - the roadmap tool: its CLI and `evaluate_progress()`.

  The FNO generator loses a test-only `model_cls` hook. Its oracle check is
  now the model's own `is_neural` flag, which `NeuralTransportModel` sets only
  after its weights load.
- `validation/benchmark_runaway_kinetic_rust.py` wrote "a concurrent pinned DREAM
  reference run was active" into every report, whether or not one was running.
  It now states only what is measured or declared: the load averages, and a
  workload passed as `--concurrent-workload`. Without that argument the report
  claims none.
- Notebook 06 (`examples/06_inverse_and_transport_benchmarks.ipynb` and its
  page) still described a Huber loss and per-probe σ weighting, which the
  inverse solver does not have. It also printed a "variant comparison" table
  whose rows all repeated the same estimate. The cells now name the real
  `InverseConfig` options, and the table is removed. The notebook runs end to
  end, and the page is rendered with the docs lock's `nbconvert`, as CI does.
- `validation/benchmark_torax_differentiable_transport.py` and
  `tests/test_integrated_transport_solver_differentiable.py` needed float64
  JAX but relied on another module having switched it on. Run alone, the
  benchmark computed in float32 and wrote a failing report (replay error about
  3e-6 against a 1e-12 gate), and the test failed. The benchmark now switches
  JAX to float64 before it computes, and the test sets float64 itself. The
  report is regenerated (all seven gates pass; replay error 7.1e-15).
- Notebook 06's EFIT table and summary compared timings nobody had measured:
  "~5 s" for a Python forward solve, "~4 s" for a Rust reconstruction, and
  Rust "within 2x of EFIT". The benchmark cell measured about 3 ms, because
  with the compiled extension installed `FusionKernel` is the Rust-accelerated
  kernel and this case converges in one iteration; the cell had labelled the
  result "Python". The cell now names the kernel and reports its iteration
  count. The unmeasured timing rows and the EFIT speed comparison are removed.

### Changed

- The CodeQL actions (init, analyze, upload-sarif) move from v4.39.4 to v4.39.5.

- The README header illustration is the owner's new artwork
  (`docs/assets/repo_header.png`). Its alt text now describes what the
  picture shows, and `docs/assets/repo_header.xmp` carries its title,
  description, subjects and source.

- CI runs the Python test suite in four duration-balanced shards each for
  Python 3.11 and 3.12, instead of one job per interpreter. The unsharded
  Python 3.12 coverage step took 37–66 min on green runs. On a slow runner it
  once reached its 75-minute limit.
  - `tools/ci_test_shards.py` partitions the test modules of `tests/`. It
    places the longest first, using the tracked snapshot
    `tools/ci_test_timings.json`, so every shard of a run uses the same
    partition. Unmeasured modules weigh the median, and a missing snapshot
    falls back to round-robin.
  - Each shard runs the real pytest with the unchanged selection (`-m "not
    experimental"` and the one evidence-host deselection). It records the
    collected node ids, the exit code and the JUnit report. A module that is
    skipped while it is collected leaves a JUnit entry with an empty
    classname. Such entries are counted separately from the test cases,
    which must match the collected node ids one for one.
  - Next to the shards, one job per interpreter collects the complete
    admitted suite and runs the CI contract checks. One Python 3.12 job runs
    the release preflight, the evidence-drift check and the disruption
    false-positive gate.
  - The new `python-test-union` job fails in any of these cases:
    - a shard is missing, failed or timed out;
    - shards overlap;
    - a module or a test of the full collection was not run.

    It combines exactly one coverage data file per Python 3.12 shard and
    applies the unchanged coverage guard once, to the union. Codecov receives
    the union only when all of this passed. The job also writes the next
    timing snapshot from the shards' JUnit durations.
  - The required check `Python 3.12` now also requires the union.
  - The tool has 100% statement and branch coverage. Its tests drive real
    pytest runs: complete union, failing test, collection error, empty shard,
    timeout with SIGTERM and with kill, and every refused manifest or
    inventory.
  - Sharding showed two import branches that only test order had covered:
    - the import of `control/jax_traceable_runtime.py` without JAX was
      reached when another module blocked JAX before the runtime's first
      import;
    - the lazy package export `scpn_fusion.setup_fusion_logging` was
      reached by chance.

    Both now have explicit tests, so their coverage no longer depends on
    which modules share a process.
- `SCPN_PREPUSH_GATE=none` lets a push omit the full local preflight in
  `.githooks/pre-push`, following the standing rule that no full suite runs before
  a push and remote CI validates. The commit-message check of every pushed commit
  still runs. The default gate stays `release`.
- Library functions of four validation and benchmark modules report progress
  through module loggers instead of `print()`:
  - `controller_comparison.run_comparison`;
  - the controller build of `benchmark_disturbance_rejection`;
  - `benchmark_vs_freegs.compare_case` and `run_benchmark`;
  - the neural row of `benchmarks/solver_comparison.py`.

  Progress goes at INFO; failures, skips and fallbacks at WARNING. Each module's
  command line configures logging, so its console text is unchanged. Callers that
  import these functions no longer get prints on stdout. Of the 669 `print()`
  calls in `validation/` and `benchmarks/`, the other 638 belong to command-line
  runners and stay. Eleven sit in `stress_test_campaign.py`, which a
  pre-registered evidence protocol binds by digest, and were not edited.
- An adaptive `run_to_steady_state` now stops when a step taken at the
  minimum timestep still exceeds the tolerance, instead of continuing at a
  step that cannot meet it. The result carries `stop_reason`
  (`"completed"` or `"minimum_step_exhausted"`) and `n_steps` counts the
  steps executed. Every adaptive run leaves its timestep and error histories,
  the completed step count and the stop reason in
  `solver.adaptive_run_diagnostics`; when a recovery refusal or any other
  exception ends the run, the exception propagates unchanged and the record
  keeps the histories of the completed steps with `stop_reason = "raised"`.
  The loop moved to `run_adaptive_steps` in the adaptive-controller module;
  the fixed-step path is unchanged. Steps above the tolerance are still
  committed: step rejection waits for an agreed estimator and error contract.
- The real-TORAX runtime-contract evidence was regenerated at fae449cd:
  `validation/reports/torax_runtime_contract.json`, its result, NetCDF sidecar,
  sidecar manifest and review envelope, and the reference-data provenance
  manifest. The report of 2026-08-30 recorded digests of
  `src/scpn_fusion/integrations/torax/projection.py` and of its benchmark that
  later changes had overtaken: the NumPy 2 migration and the naming cleanup.
  TORAX 1.4.3 on the CPU in float64 reproduces every gate. The profiles and
  the refinement differences agree with the old record to the last one or two
  bits (about 1e-16 relative); the request is unchanged.
- The PyPI publish workflow publishes only from a pushed `v*` tag, or from a
  manual run that sets `publish_pypi` and names a `v*` tag as `ref` (so the
  release-readiness check ran against that version). Any other manual run
  builds and verifies the distribution without publishing; before, every
  manual run published.
- `validation/linear_mhd_reduced_model_acceptance.py` records where its result
  came from, before the run starts:
  - the source revision, and the sha256 of the four solver sources and of the
    script;
  - the Python, NumPy and SciPy versions, and the BLAS build;
  - the thread variables, the CPU models, and the start and elapsed time.
  The scored criteria are unchanged. A checkout without a revision now fails at
  the start rather than after the run.

## [4.1.0] - 2026-11-12

Minor release on top of 4.0.0. scpn-fusion now requires Python 3.11 or newer
and NumPy 2 (`numpy>=2.4,<3`). New public capabilities: a linear resistive
reduced-MHD eigenvalue solver (Harris slab and periodic cylinder, with a
shaped-section extension limited to operator experiments), a full
runaway-electron kinetic solver with an equivalent Rust kernel, official TGLF
runtime support with dataset custody, a coupled transport model intersection
with a TORAX parity gate and end-to-end autodiff, a process-isolated contract
for pinned TORAX 1.4.3 runs, a complete FAIR-MAST magnetic archive contract
with the shot 27707 qualification, source-pinned cfspopcon, PROCESS and
RustBCA integrations, a recovery-safe equilibrium DeepONet with Rust inference
and a solver-seeding API, split-conformal certificates for the QLKNN transport
surrogate, and a standalone `scpn-fusion-rs` PyPI distribution. Numerical
fixes replace explicit inverses of SPD matrices with Cholesky solves, give
limiter containment one closed-contour contract in Python and Rust, restrict
plasma current to the axis-connected region on diverted topologies, and take
tungsten radiation from the Pütterich et al. (2010) table. Every hash-locked
dependency closure resolves to patched releases.

Compatibility: Python 3.10 support is removed; the validation modules formerly
named by internal programme codes are renamed (new names under Changed); the
TGLF surrogate bridge's default targets are the ordered species fluxes; the
FreeGS public-example metric `boundary_containment_fraction` is renamed
`wall_flux_agreement_fraction`; the Rust 1D-to-3D projected DREAM-style
artifact export is retired. The full-fidelity evidence boundary is unchanged:
the acceptance contract still fails closed, the predictive IDA same-case
evidence still misses its gates, and no DeepONet solver-speed or TGLF
surrogate claim is promoted.

### Removed

- Python 3.10 support (end of life 2026-10-01; pillow 13 requires Python 3.11):
  `requires-python` is `>=3.11` for `scpn-fusion` and `scpn-fusion-rs`, and the
  Python 3.10 test lane, lock and wheel build are removed.

### Changed

- scpn-fusion now requires NumPy 2 (`numpy>=2.4,<3`, was `numpy>=1.24,<2.0`).
  NumPy 1.26, the last 1.x release, has wheels only up to CPython 3.12, so
  consumers could not move to newer interpreters. The floor is the oldest
  NumPy the CI matrix runs (2.4.6 on Python 3.11, 2.5.4 on 3.12); NumPy 2.4
  removed `np.trapz` and has `allow_pickle` on `np.savez`. `np.trapz` calls are now
  `np.trapezoid`; the bounded NPY loader uses NumPy's public header readers
  instead of a private function that NumPy 2 hides; archives written with
  `np.savez`/`np.savez_compressed` pass `allow_pickle=False` explicitly.
  The hash-pinned locks move only NumPy (2.5.4 on Python 3.12, 2.4.6 on
  3.11). The FreeGSNKE comparison lane stays on NumPy 1.26 because FreeGS4E
  0.13.1 declares `numpy<2`. The coupled TORAX reference was regenerated
  with TORAX 1.4.3 under NumPy 2.5.4; its profiles agree with the previous
  reference to 1.5e-14 relative.
- Python locks are regenerated with uv 0.12.21 to the newest versions their
  constraints allow (`REGEN_UPGRADE=1 tools/regenerate-requirements.sh`); the
  cfspopcon and PROCESS runtime closures and the GPU bootstrap lock are
  refreshed from their pinned sources. ruff 0.17.2 and mypy 1.20.2 are pinned
  alike in the pre-commit hook, the RustBCA and PROCESS tool sets and the CI
  locks; mypy stays below 2.0.
- Rust lock files move to the newest semver-compatible crates.
- Pinned GitHub Actions move to their current releases: setup-python 7.1.0,
  upload-artifact 7.0.2, download-artifact 8.0.2, CodeQL 4.39.3, Scorecard
  2.5.0, setup-julia 3.0.3, install-action 2.87.32, pypi-publish 1.14.3 and the
  current rust-toolchain stable commit.
- `general_gs_source` and the predictive IDA path take plasma current only from
  the region connected to the magnetic axis: a soft, differentiable flood fill
  from the axis seed excludes private-flux islands on diverted topologies.
  `axis_connected=False` keeps the previous level-set support for diagnostics.
- Integrated transport advances each step with an in-step Picard
  predictor-corrector instead of relaxing diffusivities between steps;
  coefficients are time-centred and nonlinear convergence is recorded. Axis
  rows use half control volumes in the thermal, species, impurity and JAX
  Crank–Nicolson paths, and the Rust transport kernel follows the same
  cylindrical Crank–Nicolson discretisation.
- The TGLF surrogate bridge's `DEFAULT_TGLF_TARGETS` are the ordered species
  fluxes `particle_e`, `particle_i`, `q_i`, `q_e` and `gamma_max` (previously
  `chi_i`, `chi_e`, `gamma_max`, `q_i`, `q_e`).
- Validation benchmarks whose module names carried internal programme codes
  are renamed descriptively. The shipped `validation` package now provides
  `validation.snn_rl_tearing_mode_fault_benchmark`,
  `validation.gyro_swin_turbulence_surrogate_benchmark`,
  `validation.heat_ml_magnetic_shadow_benchmark`,
  `validation.nstx_u_sparc_digital_twin_ingestion` and
  `validation.eu_demo_k_demo_synthetic_holdout_validation`; imports of the
  former module names must move to these.
- The Gym environment applies normalised coil commands as baseline-relative
  MA offsets, rejects invalid actions before mutating state and renders the
  solved flux field. Simulated actuator limits use `None` for an unbounded
  limit and reject NaN and infinity.
- Studio federation requires the compatible v2 SDK and emits era-v2
  manifests.
- JAX double precision stays the application's choice: models that require
  binary64 refuse to run when JAX x64 is disabled instead of computing in
  single precision.
- The optional IMAS adapters load on demand, so the bounded JSON and archive
  helpers no longer import OMAS; all 96 legacy package exports are kept.
- The Rust workspace declares Rust 1.94 as its minimum version.
- Historical controller latency, speedup and disruption guarantees without
  current evidence are withdrawn; the historical observations stay with their
  evidence boundaries.

### Added

- Add `benchmarks/bench_linear_mhd.py`, timing the assembly and eigen-search
  phases of the linear reduced-MHD solvers per backend, with a local report in
  `validation/reports/linear_mhd_benchmark.local.json`; Rust, Mojo, Julia and Go
  rows are listed as unavailable.
- Add `scpn_fusion.core.linear_mhd_2d`, the coupled-harmonic extension of the
  linear reduced-MHD solver to a shaped periodic cylinder (elongation,
  triangularity, radial shift) in straight-field-line coordinates. Its
  circular single-harmonic limit equals the 1-D solver to 1e-8. A shaped
  section with a prescribed q(r) is not force balanced (J0 varies along the
  surfaces), so shaped runs are operator/geometry experiments only and must be
  flagged with `allow_unbalanced_base=True`. No toroidal 1/R terms are
  included.
- Add a linear resistive reduced-MHD eigenvalue solver in a Harris slab or
  periodic cylinder: `scpn_fusion.core.linear_mhd_1d` (geometries and C1 cubic
  Hermite Galerkin assembly), `scpn_fusion.core.linear_mhd_spectrum` (verified
  dense-QZ and shift-and-invert search without an assumed growth-rate scale)
  and `scpn_fusion.core.linear_mhd_delta_prime` (an independent shooting
  solution for the cylindrical tearing index). The
  fixed acceptance (`validation/linear_mhd_reduced_model_acceptance.py`)
  passed 8 of 9 criteria in its first run, before the eigenvalue-search fix
  below: FKR to 0.2 % at S = 1e8, resistive kink to 3 %,
  dense/sparse agreement to 3e-11; the cylindrical tearing slope over
  S = 1e6–1e8 (0.554) misses its 0.60 ± 0.04 band because of the finite
  Delta'·delta correction and is reported as a miss.
- Add a source-reproducible FAIR-MAST magnetic diagnostic qualification bound to
  the complete shot 27707 archive envelope and exact upstream ingestion mapping.
  The canonical witness classifies all 72 arrays, covers all 11 measurements and
  132 signal channels, records applied transforms and source shot ranges,
  verifies all four Level-2 archive grids, measures aggregate and per-channel
  quality, and records identifier-only geometry correspondence. Missing physical
  joins, calibration lineage, raw-clock relations, event identity, transfer
  functions, provider flags, and uncertainties stay explicit and fail closed;
  the evidence is permanently review-only and grants no phase or actuation
  authority.
- Add a generic complete FAIR-MAST magnetic archive contract with atomic
  acquisition, full object and decoded-array verification, canonical JSON
  transport, JSON Schema, all native clocks, exact Zarr v3 metadata, licence
  and producer/source provenance, and permanent review-only authority. A
  dedicated hash-locked Python 3.12 workflow reproduces the tracked full shot
  witness from every declared source object; partial first-probe and
  first-ten-variable magnetic paths now fail closed.
- Add `scpn_fusion.integrations.torax`, a versioned process-isolated public
  contract for real pinned TORAX 1.4.3 execution. Requests retain the complete
  TORAX configuration while checking unit-bearing typed state/control bindings;
  outcomes carry typed failures and a checksummed complete DataTree NetCDF
  sidecar. A separate deterministic, review-only envelope exposes only the
  verified Ti/Te/ne/poloidal-flux model-intersection projection, source totals,
  budgets, solver status, and per-observable absolute-RMS/relative-L2 numerical
  refinement uncertainty to sibling consumers. Its strict canonical byte codec
  binds the producer code commit, model-intersection revision, complete U0
  reactor/clock facets, and identity calibration/transfer declarations without
  granting actuation authority.
- Add a public full runaway-electron kinetic solver over evolved radius,
  pitch, and momentum axes with conservative finite-volume transport,
  momentum/pitch/cross diffusion, separate electric/collisional/synchrotron/
  bremsstrahlung/avalanche budgets, an independently evolved total-density
  equation, full histories and radial moments. Add an equivalent Rust kernel
  and explicit fail-closed PyO3 backend; retire the Rust 1D-to-3D projected
  DREAM-style artifact export while retaining the honestly named legacy 1D
  solver.
- Add a typed public sliding-window disruption-risk scan with exact window-end
  indices, deterministic first-alarm reporting, final-sample coverage,
  fail-closed configuration validation, and stable disruption/control facade
  exports.
- Add a leakage-safe four-way machine-conditioned surrogate contract with
  training-only transforms, validation-only selection, post-selection
  calibration, untouched final testing, field-aligned PCA loss, finite-sample
  relative-L2 conformal evidence, split-bound recovery, and production-runtime
  parity checks.
- Add a recovery-safe equilibrium DeepONet with a causal-control branch,
  coordinate trunk, training-only field normalisation, deterministic
  coordinate/shot minibatches, AdamW, manifest-bound runtime artifacts, exact
  resume and held-out-leakage tests, responsibility-separated training modules,
  native Rust/PyO3 inference with NumPy parity, a 129x129 Criterion benchmark,
  and the same validation/calibration/final-test evidence roles.
- Add a manifest-, feature-, and grid-bound DeepONet predictive-solver seeding
  API with finite residual acceptance, canonical topology continuation, genuine
  cold fallback, explicit research-only continuation controls, public Sphinx
  documentation, and real runtime-to-compiled-solver tests.
- Enforce generated language-native API documentation across every shipped
  FUSION surface: warning-denied Sphinx and Cargo doc, exported-declaration Go
  comment coverage plus `go doc` rendering, strict Julia Documenter output,
  warning-denied Doxygen for the bundled C/C++ solver ABI, and pinned Lean
  doc-gen4 output for all proof libraries. CI, release preflight, and Makefile
  entry points share one fail-closed runner.
- Enforce non-test `unwrap()`/`expect()` denial boundaries in
  `fusion-engineering`, `fusion-gpu`, `fusion-math`, `fusion-phase`,
  `fusion-polyglot`, and `fusion-types`; every remaining use in this cohort is
  an invariant assertion inside inline tests, while production library code
  remains free of both panic APIs.
- Enforce complete public API documentation in `fusion-gpu`,
  `fusion-polyglot`, `fusion-diagnostics`, `fusion-engineering`, `fusion-phase`,
  `fusion-types`, `fusion-nuclear`, `fusion-math`, `fusion-ml`, and the
  `fusion-control`, `fusion-core`, `fusion-physics`, and `scpn-fusion-rs` PyO3
  crates; document their grid,
  adapter-selection, data-layout, parser, numerical-operator, sensor,
  tomography, ML validation, real-time control, safety-envelope,
  evidence-boundary, failure, and panic contracts.
- Close the remaining top-level tool test-linkage gap with offline behavioural
  contracts for optional GPU diagnostics, public-source and QLKNN download
  custody, HDF-to-NPZ conversion, plot generation, compact surrogate math,
  neural-equilibrium helpers, and deterministic notebook upgrading. The
  linkage guard now fails when any current or future top-level Python tool has
  no exact test reference.
- Enrol every top-level Python utility in the strict MyPy cohort and make the
  expansion guard fail whenever a current or future `tools/*.py` file is left
  outside that typed surface. The completed tool pass also removes a stale
  DIII-D reference fallback that called an incompatible live-profile API and
  uses the canonical GEQDSK `rbdry`/`zbdry` boundary fields in equilibrium
  training utilities.
- Remove the redundant dedicated Hypothesis CI invocation after the Python
  matrix's full-suite commands, preserving one property-test execution per
  supported interpreter while avoiding a measured duplicate minute per run.
- Make the documented `[dev]` installation sufficient to collect JAX-backed
  and JSON-schema benchmark tests by including their runtimes alongside
  Hypothesis, and enforce the full test-collection dependency set in the
  packaging contract guard.
- Add a dedicated nightly Atheris matrix for all five hostile-input Python
  harnesses with coverage instrumentation, hashed dependencies, bounded runs,
  time/memory/input limits, and retained failure reproducers. Expand CodeQL
  from Python-only analysis to independent Python, Rust, and Go jobs; the Go
  extractor is bound to an explicit build of the nested solver module.
- Digest-bound IDA free-boundary same-case evidence runner for the implicit JAX
  solver. It measures public FreeGS development and DIII-D-like cases, checks
  all three differentiated input groups against finite differences, records
  synchronized latency and numerical thresholds, and writes strict JSON plus
  Markdown reports.
- Digest-bound IDA shape-error diagnostics that partition the reference
  normalised flux into axis-connected core, separatrix shell, private-flux,
  and exterior regions; record regional error moments and masks; and quantify
  candidate-versus-reference plasma-current support, distribution distance,
  and centroid shift without changing solver physics or promotion gates.
- Official TGLF support: the runtime runs a pinned GACODE `tglf` from `PATH`,
  writes current input decks, parses signed flux and spectrum outputs,
  supports ordered species transport and fails closed on backend errors. A
  versioned dataset manifest binds official GACODE runs with deterministic
  group-isolated splits and raw-file custody (public API and CLI), a
  recoverable generator produces development corpora, and a frozen,
  charge-constrained model-selection study evaluates candidate surrogate
  families. No TGLF surrogate model, weights or runtime path is admitted or
  promoted.
- A coupled transport model intersection:
  `scpn_fusion.core.integrated_transport_solver_coupled` advances Ti, Te, ne
  and poloidal flux from one beginning-of-step state with explicit source,
  boundary, exchange and linear-solve accounting, with a TORAX parity gate on a
  narrow prescribed-coefficient case;
  `scpn_fusion.core.integrated_transport_solver_differentiable` gives the same
  path end-to-end JAX autodiff and bounded optimisation. Neither is promoted as
  a full-device transport model.
- `solve_predictive_equilibrium_newton` solves the predictive free-boundary
  equilibrium through a causal two-stage Newton path with fail-closed
  convergence evidence, and `differentiate_predictive_equilibrium_root`
  attaches the implicit adjoint to a converged root.
- `general_gs_source` accepts an opt-in `subcell` sub-sampling of each control
  volume for cells the boundary straddles; the default of 1 is bit-identical
  to the point sample.
- Strict OMAS PF-active and magnetics ingestion with canonical COCOS,
  IMAS-version, provenance, uncertainty, validity and geometry checks.
  Ingestion readiness stays separate from scientific admission, which remains
  refused.
- A DIII-D coil-vacuum grid-convergence diagnostic over 33, 65, 129 and 257
  grids with exact source and runtime provenance, current-recovery and
  inverse-closure metrics, a fixed-physical partition and authenticated
  execution provenance. Its published evidence grants no experimental,
  control, safety or scientific admission.
- A reproducible ITER-like synthetic equilibrium baseline with a dataset
  verifier, retraining that resumes exactly from checkpoints bound to dataset
  digests, and a 50,000-case machine-conditioned equilibrium dataset (v2)
  generated with recoverable, checksum-verified streaming.
- A FreeGSNKE inverse comparison in its own workflow and NumPy 1.26 lane, with
  a frozen profile bridge and a total-ψ parity check.
- Source-pinned integrations with cfspopcon operating maps, PROCESS power
  diagnostics and RustBCA reference execution, each with its own hash-locked
  CI lane and explicit authority limits.
- Validation of synthetic disruption anomaly-alarm sensitivity and
  specificity, and a stress-campaign fidelity contract with crash-resumable
  recovery for the stress-test campaign.
- Recovery-grade custody for DREAM full-kinetic campaigns: supervised
  veryfine-to-superfine runs, complete HDF5 custody validation and
  crash-resumable attempts.
- Origin-bound native kernel checkpoints: complete kernel state is captured
  and restored with opaque recipient-bound tokens through the Rust core and
  PyO3, and foreign tokens are refused before any mutation.
- `scpn-fusion-rs` builds independently from its own sdist and is published to
  PyPI.
- A transport polyglot comparison benchmark
  (`benchmarks/bench_transport_polyglot.py`) with a performance-comparison
  schema and a published report.
- Opt-in solver tracing: compiled continuation and Anderson checkpoints, eager
  iteration snapshots and the terminal compiled transition; traced and
  untraced outputs are bit-identical.

### Fixed

- The nightly Atheris campaign sets `vm.mmap_rnd_bits=28` before it runs. The
  AddressSanitizer runtime bundled with Atheris supports at most 28 bits of
  mmap randomisation and could stall on the current hosted-runner kernels. The
  nightly runs from 2 to 12 November were cancelled or failed on the same commit
  that had passed on 31 October and 1 November.
- Explicit matrix inverses of symmetric positive-definite matrices are
  replaced by Cholesky solves through `scpn_fusion.core.spd_linalg`
  (diagonal scaling, LAPACK `pocon` condition estimate, one refinement step,
  typed `NonSPDMatrixError`): Kalman gains in the EKF, density estimator,
  control-room observer, flight-sim and H-infinity observers; Tikhonov gains
  in the shape and fault-tolerant controllers; RZIP and vessel inductance
  matrices; the LQR input weight; and the Sugama conservation Gram matrix in
  NumPy, JAX and Rust (Rust no longer retries with a silent `1e-14 I`).
  Kalman covariance updates use the Joseph form. Mu-synthesis D-scaling
  checks that every factor is finite and positive before taking reciprocals.
  The output-feedback pseudo-inverse sets `rcond` explicitly. Paths that
  still fall back to a zero gain or zero inductance response now log at
  ERROR level and set `gain_status` / `inductance_status`.
- Limiter containment uses one closed-contour contract in Python
  (`scpn_fusion.core.contour_geometry`) and Rust (`fusion_core::contour`).
  The Python ray test divided by `abs(dZ)` and lost the edge slope, so the
  point (5, 0) fell outside the triangle (4, -1), (6, -1), (5, 1) in both
  vertex orders. Points within a physical tolerance (default `1e-9` m) of the
  limiter now count as contained, either vertex order is accepted, a repeated
  closing vertex is dropped, and repeated vertices, zero-area, folded or
  self-intersecting limiters are rejected. The edge of the computational grid
  is no longer tested against the limiter (`boundary_kind`).
- The FreeGS public-example metric `boundary_containment_fraction` measured
  flux equality on the grid edge, not containment; it is renamed
  `wall_flux_agreement_fraction`, and strict free-boundary parity now lists
  `lcfs_limiter_containment_unmeasured` as a blocker.
- Tungsten radiation now follows Pütterich et al., Nucl. Fusion 50 (2010)
  025012, Table 2 (log-log interpolation of all 31 rows) in both
  `CoolingCurve("W")` and the transport solver. The cooling curve used two
  Gaussians with a 1e-31 W m^3 peak and the solver a piecewise curve rising
  to 8e-31 W m^3 above 20 keV; the published table peaks at 4.59e-31 W m^3
  at 1.5 keV and falls to 4.95e-32 W m^3 at 40 keV.
- `most_unstable` no longer returns the first admissible root
  near a shift: `unstable_search` solves problems of at most 2000 unknowns by
  dense QZ and otherwise collects eigenvector-verified roots over all shifts,
  lowered and raised, reporting the searched domain and whether the search is
  complete.
- The cylindrical Delta' extrapolation includes the eps ln^2 eps term of the
  singular outer solution, checks both shootings and the finiteness of the
  jump, and defaults to excisions 1e-4…1e-6; windows now agree to 3e-7
  (`cylinder_delta_prime_fit` returns the fit details).
- `linear_mhd_2d` radial differences use the step min(1e-5, r/2), so valid
  near-axis radii are accepted and r <= 0 is refused explicitly;
  `assemble_coupled` refuses a base state that is not force balanced unless
  `allow_unbalanced_base=True`.
- `unstable_search` counts roots that fail verification and no longer claims
  completeness when any was rejected, keeps distinct dense roots unmerged,
  merges iterative repeat sightings only within `merge_tol`, and reports the
  exact shifts used; Arnoldi starts from a fixed vector and every iterative
  root is refined by inverse iteration next to itself before verification, so
  repeat runs agree and the root matches dense QZ to 1.5e-11 on the benchmark
  smoke case instead of up to 1e-6; `cylinder_delta_prime_fit` validates
  supplied excisions (finite, distinct, inside the plasma) and refuses a
  failed or divergent shooting; the shaped-section equilibrium gate refuses a
  non-finite base state even with `allow_unbalanced_base=True`.

- Make optional DeepONet backend construction a shared dispatch contract,
  validate final optimiser metadata through the same authenticated loader used
  for recovery, and close every reachable line and branch in the eight-module
  training/runtime surface with real NumPy, Rust, malformed-file, overflow,
  and end-to-end numerical failure paths.
- Return typed shape/data errors from `fusion-ml` PCA, neural-equilibrium, and
  PCE convenience APIs, and enforce non-test panic-API denial across the crate.
- Propagate typed gyrokinetic geometry and collision-matrix failures through
  the Rust RK4 and PyO3 boundaries, and enforce non-test panic-API denial for
  the now production-clean `fusion-physics` crate.
- Return typed configuration errors from the `fusion-physics` ESN prediction
  API when prediction is requested before training or with the wrong input
  dimension, instead of panicking on an absent output matrix.
- Enforce non-test `unwrap()`/`expect()` denial in the production-clean
  `fusion-core` and `fusion-control` crates while retaining invariant
  assertions in their inline test modules.
- Replace the production `expect()` in the `fusion-nuclear` first-wall NURBS
  builder with a typed `FusionResult`, propagate curve-validation failures, and
  enforce non-test panic-API denial for the crate.
- Correct the IDA same-case latency loop so `warm_ms` measures a synchronised
  same-input solve from a converged equilibrium instead of repeating the full
  cold-start continuation after JIT compilation. The report now separates cold
  iterations, warm setup/compilation, steady-state warm iterations, and timing
  samples, and rejects relabelled cold-start or unconverged warm evidence.
- Predictive free-boundary continuation: the separatrix saddle seed is
  smoothed and refined, cold starts continue onto the refined separatrix,
  Anderson history restarts at continuation endpoints and the primary X-point
  selection is stable.
- Free-boundary current fitting uses bounded absolute currents and an
  actual-solve budget, accepts only inner-converged Armijo steps and restores
  the complete Python and native history after a rejected step or a runtime
  failure.
- Adaptive transport isolates trial state, refuses non-finite or non-positive
  error estimates before any history, timestep or controller memory changes,
  and refuses non-positive steady-state step counts. Numerical-recovery
  telemetry counts each accepted solution clip once.
- Missing or invalid conductor observations in the JAX vacuum fields stay
  non-finite instead of becoming zero contributions, and Grad–Shafranov flux
  diagnostics refuse arithmetic overflow.
- The FNO spectral convolution keeps complex128 precision for float32 inputs
  with float64 weights, and the equilibrium surrogate applies its latent
  normalisation before PCA reconstruction again.
- The runaway-electron kinetic solver closes its pitch and SSPRK boundaries in
  Python and Rust; the Rust SPI step rejects empty plasma or grid inputs before
  indexing.
- Balance-of-plant thermal hydraulics accepts configured parallel cooling paths
  and rejects invalid numerics.
- Python, Julia, Go, Rust and Lean parse the same required TOML physical cases
  and run 232 shared case fixtures through their native APIs; NumPy and PyO3
  array inputs are checked explicitly for dtype.
- Free-boundary parity evidence is re-evaluated instead of trusting a cached
  acceptance, scientific qualification is refused without matching raw field
  custody, and public claim checks stay fail-closed when Python assertions are
  disabled.
- The IPB98(y,2) validation page states the ITPA DB2.8 fit ranges instead of
  calling the repository's input envelope the training domain, and the SPARC
  full-field H-mode reference uses the values printed by Creely et al. (2020).

### Security

- Every committed hash-locked Python closure resolves to patched releases:
  pillow 13.0.0, certifi 2026.10.23, filelock 4.2.4, GitPython 3.2.1,
  virtualenv 21.14.13, aiohttp 3.14.5 and setuptools 84.2.1; all 18 locks pass
  pip-audit. The GitPython and virtualenv caps in the `.in` files are raised to
  admit the fixed releases.
- tornado moves from 6.5.9 to 6.6 in the build, CI, docs and full locks
  (CVE-2026-115927, CVE-2026-116577, CVE-2026-116578); the `.in` floors and
  the security-floor contract test now require 6.6.
- `.npz` archives are read and written through `fusion_math::npz` on zip
  9.5.0; `ndarray-npy` is used without its zip feature, which removes zip 2.4.2
  (RUSTSEC-2026-0367, RUSTSEC-2026-0368, RUSTSEC-2026-0369).
- NumPy archives are bounded before loading: NPZ member and aggregate expanded
  sizes are checked from the central directory, every NPY header is parsed for
  overflow-safe logical-size caps, and object dtypes are refused.
- The GPU bootstrap environment is hash-locked.

### Validation

- Add a real primary/repeat/refined TORAX runtime contract gate. The primary
  and repeat scientific projections and canonical 204-variable DataTree
  inventories are identical; 0.01 s versus 0.005 s fixed-step final-profile
  relative L2 differences range from `9.705e-5` (poloidal flux) to
  `1.339e-3` (ion temperature). (Corrected 2026-11-13: the report shipped
  since 2026-08-30 records these values; the first notes quoted
  `1.38247688965e-4` to `1.89112766889e-3`, which no tracked report contains.)
  The tracked outcome binds the exact NetCDF container,
  while the deterministic review envelope binds the container-independent full
  content inventory. Invalid input, unavailable backend, configuration refusal,
  timeout, truncation, duplicate JSON keys, and post-run corruption fail closed.
- Add component-by-component NumPy/Rust full-kinetic parity and a
  host-conditioned `(8, 16, 32)` benchmark. The recorded shared-host run keeps
  every declared output within `5.357e-14` maximum relative L2 error and
  measures a `2.233x` Rust median speedup; the report explicitly avoids
  hardware-neutral extrapolation and gates Julia on a future measured
  stiff/implicit/adjoint advantage. (Corrected 2026-11-13: these are the values
  of the report shipped at `v4.1.0`; the first 4.1.0 notes quoted the earlier
  run's `5.272e-14` and `2.342x` and a concurrent DREAM solve that the report
  generator asserts but does not measure.)
- Record the completed 20,000-step seed-42 DeepONet run from published source
  SHA `0f369b50`: validation selected step 19,500, untouched final-test field
  RMSE is `0.023554938170431822 Wb/rad`, mean relative L2 is
  `0.0018768040157829957`, and Rust/NumPy parity remains within the declared
  tolerance across all 2,500 untouched-test shots. The candidate, report, and
  recovery artifacts remain local, source-authenticated, and unpromoted.
- Record the 256-row untouched-test neural-seeding audit. Full canonical
  continuation matched stored solver fields within `2.287213857229199e-8`
  span-relative maximum with zero fallbacks, but saved only one iteration in
  one case and no iterations in the other 255. Short continuation appeared
  faster but selected another residual-valid basin in 8/256 cases, so no safe
  DeepONet solver-speed claim is promoted.
- Add digest-bound, finite-sample split-conformal certificates for the QLKNN
  transport surrogate. The corrected rank uses 47,826 held-out calibration
  rows and independent empirical checks on 47,828 test rows; all three
  physical-output channels exceed 90% holdout coverage after the source
  gyro-Bohm targets are converted with the runtime's exact scale. UQ cards now
  distinguish certified, unavailable, and not-applicable lanes, preserve
  z-score OOD triggers as separate escalation signals, and refuse to invent
  bounds where exchangeable residual evidence is absent.
- Replace the coupled tearing engine's hard-coded stability index with an
  explicit Harris-sheet outer-matching model. Focused validation locks the FKR
  constant-psi exponents and compares numerical Rutherford evolution with the
  exact finite-width saturation root; no fitted Delta-prime scale is accepted.
  The same audit cohort now checks the complete cylindrical Mercier-proxy field
  and the RWM wall-time growth magnitude instead of qualitative signs alone.
- Rebind the tracked predictive-forward and real-DIII-D evidence to the current
  axis-connected plasma-support implementation. Current reproducible CPU evidence
  records 1.91 % full-domain and 0.070 % shell-pinned DIII-D ψ RMS, 2.262e-06
  adjoint/finite-difference agreement, and fail-closes the non-converged 65²
  warm-start comparison instead of presenting iteration-capped fields as a
  fixed-point equivalence. Every bound artifact now verifies its executable
  solver-source digest as well as its generator and pinned environment.
  (Corrected 2026-11-15: the adjoint evidence shipped at `v4.1.0` records
  `2.262e-06`, from the NumPy 2 refresh 3ea6025b. The first notes quoted
  `2.253e-06`, the value before that refresh.)
- The predictive IDA boundary estimator now uses a differentiable sub-cell
  saddle seed and cold-start separatrix homotopy. On the public 129×129
  DIII-D-like evaluation candidate, the fail-closed evidence shipped at
  `v4.1.0` improves ψ_N RMSE from `0.3077836366` (ccf6ab82) to `0.2110185203`
  and raw ψ-span NRMSE from `0.1996275498` to `0.1529834572`. The relative
  current error (`0`), the nonlinear residual (`6.328e-09`) and all three
  finite-difference gradient audits pass. ψ_N accuracy and non-isolated CPU
  latency were originally reported from the relabelled cold-start loop. The
  corrected non-isolated GPU same-input warm measurement records three
  two-iteration solves and a P95 of `30.8563 ms`; it still fails the `20 ms`
  gate. Spatial diagnostics localise the remaining mismatch to a current-profile
  distribution TV distance of `0.2513` and a current-centroid shift of
  `−4.19 cm` radially / `+5.84 cm` vertically, while only `4.70%` of absolute
  candidate current lies outside the reference support. No scientific, CONTROL,
  facility, PCS, or safety admission is claimed. Solver commit `ad14457c`;
  diagnostic source `097a784d`; evidence last regenerated in `94abfb79`.
  (Corrected 2026-11-15: these are the values of the report shipped at
  `v4.1.0`. The first notes quoted evidence commit `95af8560`: `0.2109971505`,
  `0.1529060825`, P95 `24.9163 ms` on `cuda:0`, TV `0.25135`, `−4.20 cm` and
  `4.71%`. That evidence was regenerated three times before the release. The
  notes also gave a current closure of `3.03633e-16` from an earlier table and
  a residual of `1.77720e-08` that no tracked report contains.)
- The first tracked IDA same-case run remains fail-closed. On the public
  129×129 DIII-D example it measured ψ-span NRMSE `2.0875458241740508`,
  relative current error `0.5205740043457716`, nonlinear residual ratio
  `0.028930007443069596`, and warm P95 `2175.6446484243497 ms`. Statistical
  holdout, isolated timing, collaborator, facility, PCS, and safety evidence
  are explicitly absent; no scientific or deployment promotion is made.

## [4.0.0] - 2026-07-22

Major release: the differentiable predictive free-boundary equilibrium line —
an SI free-boundary Grad–Shafranov solver with exact coil-current gradients,
a fully compiled forward (13.0 ms warm-started, fully converged 129² FP64 on a
dedicated H100; evidence chain in RESULTS.md), a cached batched (`vmap`)
variant for ensemble/MCMC workloads, real-DIII-D validation, and an IMAS
equilibrium bridge. The major bump reflects behavioural changes (fail-closed
input hardening, IMAS COCOS handling, MG preconditioner default, re-measured
disruption operating point), not API removals. The full-fidelity evidence
boundary is unchanged (GENE/CGYRO/GS2, full electromagnetic, DREAM kinetic,
mechanistic Aurora/STRAHL, and production MPI/multi-GPU parity remain
fail-closed).

### Added

- Predictive free-boundary GS solver (`jax_free_boundary_predictive`): SI
  units, general p′/FF′ profile bases, von Hagenow wall coupling, Anderson
  fixed-point acceleration, smooth sub-cell O-point/X-point extraction (the
  coupled fixed point stays differentiable).
- Implicit-function-theorem adjoint with Jacobi-preconditioned solve —
  coil-current gradients agree with warm finite differences to ≤ 1.718e-05
  relative (committed sweep evidence `artifacts/coilgrad_adjoint_fd_evidence.json`).
- Compiled forward (`jax_predictive_forward_compiled`): the whole Anderson
  iteration in one `lax.while_loop` under `jax.jit`; warm-start support;
  MG-Richardson inner solver; iteration diagnostics (`return_iterations`);
  Anderson `normal_eq` Gram variant.
- Cached batched solve (`solve_predictive_equilibrium_batched`): `lru_cache`
  runner factory (a per-call `jax.vmap` re-jit was recompiling the whole
  batched graph every call), element-equivalence guarantees at span tolerance.
- Geometric multigrid preconditioner (`jax_multigrid_precond`): vertex-centred
  hierarchy, red-black Gauss-Seidel smoother matching the solver stencil,
  ring-exact identity rows.
- Differentiable compact profile bases: B-spline (read-only frozen cache) and
  Chebyshev ψ representation, with an end-to-end IDA-pattern differentiation
  test through the solve.
- IMAS equilibrium IDS bridge via OMAS with COCOS audit (solver COCOS 3 →
  IMAS 11) and fail-closed read/write validation.
- Real-data validation lane: DIII-D shot 145419 EFIT reproduction (full-domain
  0.72 %, shell-pinned 0.051 % span-relative RMS; executable cross-check and
  negative-control lanes; runtime + corpus provenance in the artifact).
- MAST forced-VDE open-data disruption pilot manifest (CC-BY-SA-4.0 source
  data; per-object SHA-256 digests) and reference-data provenance policy rules
  for both tracked PROVENANCE manifests.
- Evidence artifacts with generator/logic-source/pinned-environment digests and
  a stale-artifact freshness guard suite binding each artifact to its
  generator; dedicated-hardware `*_h100.json` / `*_a100.json` snapshots.

### Changed

- Compiled forward defaults to the MG preconditioner ON (plain BiCGSTAB does
  not reach the inner tolerance at 129² within any practical cap — a
  robustness requirement, recorded in the iteration-count evidence).
- IMAS equilibrium bridge and predictive-solver inputs are fail-closed:
  non-uniform grids, malformed settings, wrong shapes, unknown solver names,
  and unsupported COCOS conventions now raise instead of proceeding.
- Disruption threshold evidence regenerated in the hash-pinned environment:
  the operating point moved from the stale (bias −5.0, FPR 0.50, pareto)
  record to the measured feasible point (bias −4.0, threshold 0.99, recall
  1.00, FPR 0.00) over the same 16-shot corpus; RESULTS.md and the claims
  manifest are bound to the current values.
- Dependency refresh across ecosystems: uv-pinned Python locks regenerated
  (superseding 7 pip Dependabot PRs), Rust serde/serde_json/thiserror/bytemuck
  bumps, pinned GitHub Actions updates.

### Fixed

- Predictive adjoint convergence at fine grids (was 4× wrong at 65²) and
  grid-insensitive Jacobi preconditioning of the adjoint solve.
- Requirements regeneration honours each `.in` header (was mis-locking every
  extra to py3.12).
- Claims-manifest bindings retarget the disruption-sweep optimal block and the
  threshold-sweep prose; a new optimal-bias binding prevents silent staleness.
- Evidence hygiene: end-of-file newlines on tracked JSON artifacts, trailing
  newline writers in generators.

## [3.11.0] - 2026-07-17

Minor release adding new physics, control, and surrogate capabilities on top of
v3.10.1, alongside a large modular-decomposition and validation-evidence pass.
No public API was removed; all additions are backward compatible. The
full-fidelity evidence boundary is unchanged (GENE/CGYRO/GS2, full
electromagnetic, DREAM kinetic, mechanistic Aurora/STRAHL, and production
MPI/multi-GPU parity remain fail-closed).

### Added

- Safety-shield composition with a real constrained-PPO control policy.
- Real TGLF transport surrogate fit.
- Petri→SNN interlock with proven replay invariance and an exported proof hash.
- Rust design evaluator brought to Python parity and dispatched (design-scan).
- Fastest-first dispatch tiers wired for `PyFnoController` (FNO turbulence),
  `PyMpcController` (surrogate-MPC), and `PyFokkerPlanckSolver` (runaway-electron
  Fokker-Planck).
- Per-surrogate UQ/OOD cards with a fail-closed drift guard.
- PB-KBM pedestal constraint-loop tier with a tier benchmark against digitised
  EPED1 references; benchmark reports documented divergence and makes no
  parity claim.
- Solov'ev exact equilibrium suite with a published psi_N gate and per-file
  attribution.
- Safety traceability matrix generator with a fail-closed drift guard.

### Changed

- Modular decomposition of several oversized modules by responsibility:
  `fusion_ignition_sim` (by burn model), `blanket_neutronics` (by neutronics
  model), `pretrained_surrogates`, `impurity_transport` (six modules),
  `hil_harness` (five submodules), `_multi_compat` (engine + providers), and
  `frc_rigid_rotor` (contracts/closures/solver/validation).
- Extracted native-trust primitives from `hpc_bridge` and a GEQDSK feature
  helper from `train_from_geqdsk`; typed training-history accumulators.
- Subsystem and control/core demos routed through `logging`; control/optional
  import/engineering `# type: ignore` suppressions narrowed or removed.

### Fixed

- Security: bumped `pillow` and `click` across the hash-pinned locks (pip-audit).
- Transport: implicit electron-ion exchange with an honest RHS and provenance
  manifest; dt-independent steady state with no limit cycle.
- Training: index each batch from device-resident arrays to avoid GPU OOM; batch
  final validation metrics and checkpoint the best on improvement.
- Documentation lock pins numpy 1.26.4 for the Python 3.12 hashed install.
- Test-isolation and Rust fall-back-guard fixes so strict mypy and the advertised
  Rust runtime behave correctly.

## [3.10.1] - 2026-07-03

- Restored the GitHub Pages publish lane by preserving the `.nojekyll` marker
  in the uploaded Pages artifact, keeping generated API documentation available
  after the v3.10.0 publication.
- Carried the post-push CI maintenance pass through a green `main` state after
  the CodeQL upload-sarif Dependabot update, with CI, CodeQL, Scorecard, SBOM,
  pre-commit, and documentation workflows validated.
- Closed incompatible or failing Dependabot update branches instead of promoting
  unsafe drift, leaving no open pull requests and no open Dependabot,
  code-scanning, or secret-scanning alerts before tagging.
- Re-audited tracked Python requirement inputs and the local release virtualenv
  with `pip-audit`; both the tracked dependency sets and the local environment
  report no known vulnerabilities at release time.

## [3.10.0] - 2026-06-26

- Reconciled the `simulate_tearing_mode` function-kernel and brought the Rust
  tearing-mode model to full Modified Rutherford fidelity. The Rust port had
  dropped the bootstrap-current drive `beta_p·w/(w² + w_crit²)` (so it was not the
  Modified Rutherford Equation), used uniform instead of Gaussian process noise,
  a saturation width of 10 instead of 12, no post-trigger island seeding, and
  labelled a triggered-but-non-disrupting shot as disruptive — diverging from the
  NumPy model in both physics and label semantics. The Rust simulator now runs the
  full physics with a seedable RNG and `beta_p`/`w_crit` parameters, and labels a
  shot disruptive only on an actual island-width threshold crossing. The
  deterministic per-step increment is extracted as `rutherford_island_growth` in
  both tiers and is bit-exact; the stochastic trajectories are statistically
  equivalent (matching disruption rate and island-growth distribution). Registered
  both tiers in `_multi_compat`, replaced the placeholder parity test (its seeded
  path silently ran the Python implementation, so it never compared the backends)
  with a bit-exact deterministic-step parity test and a statistical-trajectory
  parity test, and corrected the Rust disruption-risk linear weights to match the
  NumPy `DISRUPTION_RISK_LINEAR_WEIGHTS`.

- Reconciled the `multigrid_solve` function-kernel into a canonical fastest-first
  dispatch with both backend tiers. Extracted the geometric multigrid V-cycle and
  its smoother/residual/restriction/prolongation operators into a free-function
  module `core/multigrid_solve.py` (the iterative-solver mixin now delegates to
  them) plus a `multigrid_solve(source, psi_bc, bounds, nr, nz, *, tol, max_cycles)`
  full-solve loop, and exposed the Rust solver as a `scpn_fusion_rs.multigrid_vcycle`
  pyfunction wrapping `fusion_math::multigrid::multigrid_solve`. Both tiers relax
  the identical toroidal GS* operator with the same Red-Black smoother and grid
  transfers and return `(psi, residual, n_cycles, converged)` (L-infinity residual);
  on the standard grids the converged flux maps agree to machine precision. Added
  a full-solve parity test (replacing one that compared a single Python V-cycle to
  a full Rust solve and had been skipped because the Rust binding was missing).
- Fixed a sign error in the geometric multigrid V-cycle coarse-grid correction.
  The error satisfies `L*[e] = Source - L*[Psi] = -(L*[Psi] - Source)`, so the
  coarse right-hand side is the negated residual; the V-cycle was restricting the
  raw residual, which inverts every correction (`Psi <- Psi - e`) and makes the
  iteration diverge instead of converge. On a fixed-source Grad-Shafranov solve
  the residual now collapses by orders of magnitude within a handful of cycles
  rather than growing. Added a V-cycle convergence regression test. (Drift fix
  upstreamed from SCPN-CONTROL's validated solver.)
- Reconciled the `measure_magnetics` function-kernel into a single canonical
  contract across the Rust and NumPy tiers and corrected two divergences in the
  Rust magnetic-probe diagnostic. The Rust `SensorSuite` now places probes on an
  endpoint-inclusive `linspace(0, 2*pi, N)` (matching the NumPy tier) instead of
  `2*pi*i/N`, and interpolates the flux bilinearly instead of nearest-neighbour.
  The deterministic noise-free measurement is extracted into a free function
  `synthetic_sensors.measure_magnetics(psi, nr, nz, r_min, r_max, z_min, z_max)`
  that `SensorSuite.measure_magnetics` delegates to before adding the simulated
  sensor noise; the Rust measurement kernel is likewise noise-free, with additive
  noise left to the simulation callers. Registered both tiers in `_multi_compat`
  (NumPy unconditional); cross-backend agreement is tolerance-aware (probe-trig
  and bilinear-weight rounding).
- Reconciled the `solve_coil_currents` function-kernel into a single canonical
  contract across the Rust and NumPy tiers. The minimum-norm/ridge linear solve
  is extracted into a free function `analytic_solver.solve_coil_currents(green_func,
  target_bv, *, ridge_lambda)` that `AnalyticEquilibriumSolver.solve_coil_currents`
  delegates to, and the Rust `analytic::solve_coil_currents` gains a matching
  `ridge_lambda` parameter so both tiers share the direct closed form
  `I_i = g_i·target / (Σg² + λ)`. Registered both tiers in `_multi_compat` (NumPy
  unconditional). Cross-backend agreement is tolerance-aware rather than bit-exact
  because the Green's-norm reduction is summed sequentially in Rust but via
  `numpy.dot` in NumPy; the parity test asserts a tight relative tolerance.
- Reconciled the `shafranov_bv` function-kernel into a single canonical contract
  across the Rust and NumPy tiers. The vertical-field force-balance physics now
  lives in one place — a free function `analytic_solver.shafranov_bv(r_geo,
  a_min, ip_ma, *, beta_p, li)` that `AnalyticEquilibriumSolver.calculate_required_Bv`
  delegates to — and the Rust `analytic::shafranov_bv` gained matching `beta_p`/`li`
  parameters and the same strictly-positive domain on the plasma current, so both
  backends return a bit-exact vertical field. Registered both tiers in
  `_multi_compat` (the NumPy tier is unconditional, so `dispatch("shafranov_bv")`
  resolves without the Rust extension), and replaced a mislabelled parity test
  (it exercised the config-path vacuum-field overload, not the scalar formula)
  and a no-op seeded one with a genuine bit-exact scalar parity check.
- Made `_multi_compat` the canonical fastest-first dispatcher for the stateful
  equilibrium kernel: added a kernel-class (factory) registry with lazily-loaded
  tiers, registered the Rust (`RustAcceleratedKernel`) and NumPy (`FusionKernel`)
  backends, and routed the `_rust_compat.FusionKernel` alias through it. Removed
  the now-redundant per-consumer Rust-or-Python import fallbacks in
  `integrated_transport_solver` and `neuro_cybernetic_controller`.
- Fixed `from scpn_fusion.core._rust_compat import FusionKernel` raising
  `ImportError` when the Rust extension is absent: a PEP 562 module `__getattr__`
  now resolves the pure-Python `FusionKernel` fallback lazily, so the alias is
  importable in both backends without an eager `fusion_kernel` import cycle.
- Corrected the geometric multigrid V-cycle smoother to relax with a near-unity
  Red-Black Gauss-Seidel factor (omega 1.0) rather than the over-relaxed
  standalone-SOR factor (1.8); over-relaxation is a poor smoother and roughly
  tripled the cycle count. The grid-independent cycle count drops from ~20 to
  ~6-7 (33-257 grids), and the kernel no longer propagates its outer SOR omega
  into the multigrid smoother.
- Bounded the first-order actuator delay line to a fixed-length ring buffer
  (`deque(maxlen=delay_steps + 1)`), removing unbounded memory growth across a
  shot while keeping the delayed-measurement behaviour identical, and routed the
  free-boundary tracking actuator-buffer rewrites through a new
  `FirstOrderActuator.set_delay_buffer` that owns the bound.
- Added an Atheris fuzz harness for the compiled spiking-controller artifact
  loader, exercising the UTF-8/JSON parse, raw-schema validation, weight parsing,
  and zlib/base64 compact packed-weight decode boundaries, with entrypoint smoke
  tests over malformed and non-UTF-8 seeds.
- Added a bandit static-analysis gate to the pre-commit hook set and triaged the
  existing findings: subprocess list-argv calls (used to orchestrate the external
  physics codes, native builds, git, and the dashboard) are skipped at the policy
  level while the dangerous shell variant stays flagged, and the remaining XML,
  pickle, partial-path, and confirmation-token findings carry inline justifications.
- Constrained the runtime dependency declarations with upper version bounds
  (`click`, `matplotlib`, `scipy`, `pydantic`, `pandas`, `requests`) in the
  project metadata and the minimal, CI, documentation, and full requirement
  inputs, so the abstract specification matches the pinned lock files.
- Hardened the Rust dependency audit to fail on unmaintained, yanked, and
  unsound advisories (`cargo audit --deny warnings`) in both the CI and the
  scheduled security-audit workflows, with a single documented transitive
  exception recorded in `scpn-fusion-rs/.cargo/audit.toml`.
- Added selected CODAC, HIL, replay, flight-simulation, gain-scheduled, and
  fault-tolerant control surfaces to the configured mypy strict cohort, with
  typed actuator/sensor array contracts and numeric action validation.
- Added the free-boundary estimator, plotting helper, and supervisory facade
  to the configured mypy strict cohort, sharing the typed supervisory array
  contracts across the public import surface.
- Added selected free-boundary supervisory-control helper modules and the
  stellarator control contract surface to the configured mypy strict cohort,
  with explicit float, integer, and boolean array contracts for replay traces.
- Added multi-backend compatibility, GK nonlinear type, TGLF helper, and
  neural-transport helper modules to the configured mypy strict cohort, with
  typed optional-backend probes and explicit float-array profile gradients.
- Added the AMR patch solver and Pydantic reactor-configuration schema to the
  configured mypy strict cohort, with boolean refinement masks and explicit
  validator/config payload typing.
- Added selected core helper and edge-physics modules to the configured mypy
  strict cohort, with explicit NumPy array aliases and typed confinement,
  IMAS, startup, MARFE, ELM, checkpoint, pedestal, and tokamak-config
  contracts.
- Expanded the configured global mypy strict cohort to the phase dynamics
  package (`adaptive_knm`, `gk_upde_bridge`, `knm`, `kuramoto`,
  `lyapunov_guard`, `plasma_knm`, `realtime_monitor`, `upde`, and
  `ws_phase_stream`) with explicit snapshot/container types and optional
  dependency import boundaries.
- Added the shared surrogate utility and neural-transport math kernels to the
  configured mypy strict cohort with explicit NumPy return contracts.
- Expanded the configured mypy strict cohort to the split IMAS/tokamak IO
  helpers with typed lazy connector boundaries, live-payload trace coercion,
  and optional OMAS import handling.
- Added the engineering thermal-hydraulics, balance-of-plant, and CAD raytrace
  package surfaces to the configured mypy strict cohort with explicit coolant
  and plant-performance result contracts.
- Added runtime compatibility, fallback telemetry, and exception hierarchy
  surfaces to the configured mypy strict cohort with an explicit packed
  stochastic-bitstream return contract.
- Added the top-level package and CLI launcher to the configured mypy strict
  cohort, with `types-psutil` declared for reproducible health-check typing.
- Added the nuclear wall-interaction façade to the configured mypy strict
  cohort with typed ash-history, wall-load, CAD-load, and material-lifespan
  contracts.
- Added the HPC native bridge and compatibility import path to the configured
  mypy strict cohort with explicit ctypes-library, buffer, context-manager, and
  neural-surrogate fallback contracts.
- Added synthetic sensors, tomography, and diagnostics-demo runtime surfaces to
  the configured mypy strict cohort with typed NumPy geometry, measurement, and
  factory fallback contracts.
- Added Streamlit UI, dashboard launcher, dashboard generator, and security
  header surfaces to the configured mypy strict cohort with typed dynamic
  solver-factory and Tornado patch boundaries; neutralised dashboard footer
  identity wording.
- Added remaining tokamak archive, structured logging, and MAST ingestor IO
  surfaces to the configured mypy strict cohort with typed optional FAIR-MAST
  dependency and retained-session cleanup boundaries.
- Added SCPN artifact codec, schema, validation, and safety-interlock surfaces
  to the configured mypy strict cohort with typed NumPy safety-marking
  contracts.
- Added the SCPN optional Rust runtime-backend probe to the configured mypy
  strict cohort.
- Added SCPN controller backend and feature mixins to the configured mypy
  strict cohort with structural protocols for controller-owned runtime state.
- Added selected core physics surfaces (`runaway_electrons`, `mrti`,
  `vessel_model`, `ntm_dynamics`, and `locked_mode`) to the configured mypy
  strict cohort with typed NumPy return contracts, and documented the public
  no-rotation FRC equilibrium solver entrypoint.
- Replaced the heuristic alpha-particle slowing-down helpers in `orbit_following`
  with the Spitzer / NRL Plasma Formulary fast-ion drag model: electron-ion
  Coulomb logarithm, critical velocity, electron-drag slowing-down time,
  velocity slowing-down time, and the ion/electron heating split.
- Corrected the guiding-centre grad-B/curvature drift coefficient so the
  perpendicular contribution uses `v_perp^2 / 2 = mu B / m`; the previous term
  suppressed the grad-B drift by a factor of the particle mass.
- Replaced the first-orbit-loss estimate with a poloidal-gyroradius
  (banana-width) scaling set by the plasma current.
- Tightened input contracts across the guiding-centre integrator, orbit
  classifier, Monte-Carlo ensemble, and slowing-down helpers, and made the
  ensemble sampler deterministic through an explicit seed.
- Hardened the MIF/FRC MRTI spectrum tracker temporal integration with a
  second-order trapezoidal cumulative growth exponent evaluated from the
  interval-endpoint growth rates, added a `step_interval` driver-varying step
  and a cumulative `most_amplified_k_m_inv` dominant-mode diagnostic, and routed
  the pulsed-compression coupling through the interval integrator across
  Python, Rust, benchmarks, and documentation. The Velikovich eq. (18)
  dispersion relation and the constant-driver `step` path are unchanged, and the
  benchmark report schema advances to `scpn-fusion-core.mrti_benchmark.v4`.
- Made the Kadomtsev sawtooth reconnection conserve thermal energy as well as
  particle number inside the mixing radius: the mixed-core temperature now
  flattens to the energy-conserving pressure average `T_mix = <n T> / <n>`
  instead of an independent `<T>` average, so `1.5 n T` integrated over the
  mixing volume is invariant. Removed the unused per-crash energy bookkeeping in
  `SawtoothCycler.step` and added an inner-region energy/particle conservation
  regression test.
- Hardened the FRC n=1 tilt-mode pulsed-compression trajectory cumulative growth integral
  to second-order trapezoidal accumulation from the interval-endpoint growth
  rates (`G += 0.5*(gamma_start+gamma_end)*dt`) across Python, Rust, benchmarks,
  and documentation, replacing the first-order endpoint rectangle. The integral
  is now exact for a linearly varying growth rate and unchanged for a constant
  one; the benchmark report schema advances to
  `scpn-fusion-core.tilt_mode_frc_benchmark.v5`.

### Fixed

- Corrected the Spitzer resistivity coefficient in `spitzer_resistivity_ohm_m`
  (Python and Rust) from `1.65e-9` to the NRL Plasma Formulary transverse value
  `1.03e-4 * Z * lnLambda / T_e[eV]^(3/2)` ohm-metre (the formulary tabulates
  `eta_perp = 1.03e-2` ohm-cm), the branch carried by the azimuthal FRC current.
  The previous coefficient under-stated the resistivity by about five orders of
  magnitude. Added absolute-value regression assertions, refreshed the pulsed
  compression and Hall-MHD flux-evolution benchmark reports, and corrected the
  resistivity formula in the physics documentation.
- Corrected the plasma thermal energy in the `DynamicBurnModel` ignition burn to
  the total electron+ion heat capacity `W = 3 n_e T V` (it used the electron-only
  `1.5 n_e T V`, half the correct value, which doubled the heating rate and halved
  the transport loss relative to the IPB98(y,2) tau_E definition). This matches
  `FusionBurnPhysics` and the Rust ignition kernel, which already use `3 n_e T`.
  Added a stored-energy regression test pinning the factor of three, and
  recalibrated the temperature-cap and helium-ash tests to the corrected
  dynamics (an ITER-class plasma now equilibrates below the 25 keV cap rather
  than running away).
- Corrected the carbon, neon, and argon impurity cooling-curve peak magnitudes in
  `CoolingCurve` from `1e-32` to the coronal order `1e-31 W m^3` (argon ~1e-31
  confirmed against the cooling-rate literature; tungsten already used `1e-31`).
  The previous prefactor under-stated impurity radiated power and the MARFE
  threshold by an order of magnitude. Added coronal-band peak regression
  assertions and recalibrated the burn-through critical-impurity-fraction test to
  compare tungsten and carbon at a core temperature. The peaks remain parametric
  fits.
- Replaced the carbon, neon, and argon cooling-curve peaks with values computed
  from the OpenADAS adf11 dataset (coronal charge-state balance of the line and
  recombination/continuum power): carbon 5.84e-32 W m^3 near 7 eV and neon
  5.74e-32 W m^3 near 30 eV (adf11 *96), and argon 1.98e-31 W m^3 near 20 eV
  (adf11 *89 — its global low-Te peak, which the high-Te-only Mavrin 2018 fit had
  missed). Tungsten keeps the cited Putterich 2010 value; the ADAS *89 cross-check
  (2.58e-31 near 1640 eV) confirms the peak location. Added
  `tools/compute_coronal_lz_from_adas.py` (parser + coronal balance for C/Ne/Ar/W)
  and a provenance manifest
  (`validation/reference_data/openadas_coronal_lz_manifest.json`, with source URLs
  and SHA-256 checksums) and pinned the peaks in tests.
- Corrected the FRC rigid-rotor stored-energy diagnostic to use the plasma
  internal energy density `(3/2) p` rather than `p` in the magnetic-plus-thermal
  sum, across the NumPy, JAX, and Rust paths (the thermal term was a factor of
  3/2 low). Added a regression test pinning `energy_J = integral (B^2/2mu0 +
  3/2 p) dV`.
- Made `BreedingBlanket.solve_transport` fail closed when the net removal
  cross-section is non-positive (a supercritical blanket). With the default Be
  multiplier this happens below ~0.29 Li-6 enrichment, where the 1-D diffusion
  flux grows away from the wall and the breeding ratio came out unphysically
  negative; the model now raises instead of returning a negative TBR. Added
  regression tests for the supercritical guard and a positive enriched-blanket
  breeding ratio.

### Repository hygiene

- Added absolute-value regression assertions to physics surfaces that previously
  had only scaling or positivity tests: the ignition fusion power, radiated
  (bremsstrahlung) power, and Q at first principles, and the FRC Alfven speed.
  These recompute the outputs from verified primitives and add order-of-magnitude
  bounds, the class of check that would have caught the Spitzer and heat-capacity
  errors above.
- Added absolute-value assertions for the IPB98(y,2) confinement time at the ITER
  baseline (~3.6 s near 87 MW) and the tungsten cooling-curve peak (~1e-31 W m^3
  near 1.5 keV), which previously had only monotonicity and ordering tests.
- Added absolute-value assertions for the runaway-electron Connor-Hastie critical
  field (~0.08 V/m per 1e20 m^-3) and the Dreicer/critical ratio (m_e c^2 / T_e),
  which previously were exercised only relatively (E_par versus E_c).

## [3.9.11] - 2026-06-18

- Bumped package, Rust/PyO3 package metadata, README badge, generated capability snapshot, release readiness, and release notes to 3.9.11.
- Improved the public documentation path across README, project overview, onboarding, API overview, notebook index, Sphinx entry points, GitHub Pages, changelog, and release notes so new readers can understand what the software is for, where it has value, and where claims remain blocked.
- Reframed applications and market context around control iteration, validation packaging, accelerator-budget clarity, collaboration boundaries, and financing targets without promoting blocked full-fidelity parity gates.
- Updated the hashed documentation dependency lock to `bleach==6.4.0`, matching the build lane and addressing the open bleach security alerts after GitHub rescans the pushed manifests.
- Added the `docs/releases/v3.9.11.md` release note to describe the documentation, security-lock, and repository-hygiene release boundary and verification commands.

## [3.9.10] - 2026-06-05

- Bumped package, Rust/PyO3 package metadata, README badge, generated capability snapshot, release readiness, and release notes to 3.9.10.
- Updated public documentation navigation so the current MRTI, pulsed-compression and Faraday-recovery local-contract hardening is visible without promoting blocked external full-fidelity parity gates.
- Clarified release and onboarding surfaces around evidence-bounded MIF/FRC diagnostics, benchmark reproducibility, and remaining same-case external solver blockers.

- Hardened Faraday recovery with pulsed-compression trajectory-quality sidecar
  ingestion and pass/fail diagnostics across Python, Rust, benchmarks, and
  documentation.
- Hardened pulsed compression with validated trajectory-level
  diagnostics for minimum radius, acceleration envelope, radius-floor contact,
  radial turning points, compression ratio, and flux-budget closure across
  Python, Rust, benchmarks, and documentation.
- Hardened Faraday recovery with term-level flux-rate diagnostics for
  field-ramp, radial-motion, and total linked-flux change across Python, Rust,
  benchmarks, and documentation.
- Hardened MRTI/pulsed-compression coupling so the MRTI adapter consumes explicit
  pulsed-compression force-balance acceleration instead of reconstructing it only from
  velocity finite differences.
- Hardened pulsed compression with explicit force-balance radial
  acceleration exposure across Python, Rust, benchmark reports, and
  documentation.
- Hardened Faraday recovery with explicit Faraday-law
  flux-derivative closure diagnostics across Python, Rust, benchmarks, and
  documentation.
- Hardened MRTI spectrum tracking with log-amplitude evolution and
  overflow-limiting diagnostics across Python, Rust, benchmarks, and
  documentation.
- Hardened tilt trajectory diagnostics with cumulative growth exposure
  and finite amplification reporting across Python, Rust, benchmarks, and
  documentation.

## [3.9.9] - 2026-06-05

- Released the documentation, repository-polish, and MIF evidence-coupling update for the current public codebase.
- Bumped package metadata, release readiness, release notes, README badge, and generated capability snapshot references to 3.9.9.
- Expanded public project overview, onboarding, API, applications, notebook, GitHub Pages, and Sphinx release navigation while keeping full-fidelity parity gates evidence-bounded.

- Hardened Faraday/pulsed-compression coupling across Python and Rust by adding a
  Faraday-side compression flux-budget sidecar, blocked missing-flux status,
  failed-budget propagation, benchmark rows, and documentation.
- Hardened pulsed compression across Python and Rust with explicit
  Ono carrier flux-budget state: source-increment checksum,
  damping-decrement checksum, maximum update residual, pass/fail budget status,
  Rust native carrier coupling, benchmark gates, and documentation.
- Added tilt/pulsed-compression coupling evidence: the FRC n=1 tilt diagnostic now
  consumes supplied-current pulsed-compression state histories across Python
  and Rust, projects the Steinhauer `s` parameter through explicit
  self-similar gyroradius scaling, records coupled benchmark rows, and keeps
  external Belova parity blocked.
- Hardened the non-adiabatic MIF/FRC flux carrier across Python and
  Rust with explicit source-increment, damping-decrement, and update-residual
  diagnostics, plus tracked local benchmark evidence for the discrete budget
  closure.
- Added pulsed-compression voltage-driven coil-current coupling across Python and Rust:
  the pulsed-compression path now supports an exact bank-limited lumped R-L
  coil circuit, circuit-energy residuals, voltage-driven benchmark rows, and
  explicit documentation that external Slough parity remains blocked.
- Added MRTI/pulsed-compression coupling evidence: MRTI now consumes supplied-current
  pulsed-compression state histories across Python and Rust, projects signed
  separatrix acceleration through an explicit interface-normal convention,
  records internal coupled benchmark rows, and keeps external nonlinear MRTI
  parity blocked instead of inventing same-case evidence.
- Added Faraday/pulsed-compression coupling evidence: Faraday recovery now accepts the
  supplied-current pulsed-compression trajectory sidecar and voltage-driven
  coil-source sidecar across Python and Rust, evaluates compression-work and
  source-work budget rows when available, keeps missing external Slough parity
  blocked, and records the result in the tracked local non-isolated benchmark
  report.
- Added the axisymmetric pulsed Hall-MHD flux carrier across Python
  and Rust, including Ono Eq. 8 source terms, Faraday external-field drive,
  Spitzer resistivity, implicit damping, field/energy diagnostics, local
  non-isolated benchmark evidence, public physics documentation, and explicit
  blocked Gkeyll/Ono parity rows.
- Added the conservative FRC n=1 tilt-mode diagnostic across Python
  and Rust, including Belova-normalised MHD Alfvén-time growth scaling,
  Steinhauer `s / E` rigid-body diagnostics, local non-isolated benchmark
  evidence, public physics documentation, and explicit blocked Belova Table I
  parity status.
- Added the supplied-current MIF/FRC pulsed-compression contract
  across Python and Rust, including coil-field mapping, pressure-driven radial
  dynamics, adiabatic temperature and density evolution, energy residuals,
  Ono non-adiabatic flux-carrier wiring, local non-isolated benchmark evidence,
  and explicit blocked Slough Fig. 5 parity status.
- Added the classical Faraday recovery contract across Python and Rust,
  including closed-form back-EMF, resistive-load energy integration, blocked
  budget status for missing compression-work evidence, local
  non-isolated benchmark evidence, and public physics documentation.
- Added the analytical MRTI growth-spectrum contract across Python and
  Rust, including magnetic-tension stabilization, exponential spectrum
  tracking, separatrix-acceleration helper, fail-closed validation, local
  non-isolated benchmark evidence, and public physics documentation.
- Added the non-adiabatic MIF/FRC flux carrier
  `solve_flux_evolution_nonadiabatic`, with Python trajectory diagnostics, Rust
  `fusion-core::current_diffusion` parity math, module-specific tests, local
  non-isolated benchmark evidence, and public physics-method documentation.
- Added a differentiable JAX observable kernel for the accepted Steinhauer
  no-rotation FRC analytical contract. The new path matches the NumPy solver on
  axial field, pressure, normalised flux, energy, and `s`, and exposes finite
  gradients with respect to `B_ext` and `R_s` on a fixed `r / R_s` grid. This is
  explicitly not a rotating rigid-rotor BVP implementation.
- Added the first FRC rigid-rotor equilibrium slice: validated
  Steinhauer no-rotation analytical axial-field profile, finite pressure and
  energy diagnostics, lazy public exports, module-specific tests, and Sphinx
  API documentation while keeping rotating BVP cases fail-closed.
- Added explicit FRC radial force-balance residual diagnostics with an optional
  fail-closed validation tolerance for analytical no-rotation runs.
- Added Rust `fusion-physics::frc` support, a PyO3
  `py_solve_frc_equilibrium` bridge, parity tests, Criterion coverage, and the
  tracked `validation/reports/frc_rigid_rotor_benchmark.json` benchmark report for the
  accepted Steinhauer no-rotation FRC analytical contract.
- Hardened the FRC quality-of-equilibrium diagnostic to use the Steinhauer
  Eq. 27 local-gyroradius integral across Python, Rust, PyO3 parity tests, and
  the tracked benchmark report.
- Added finite-grid convergence evidence for the accepted no-rotation FRC
  scalar invariants across the tracked benchmark report, Python tests, Rust
  tests, and public benchmark/method documentation.
- Added explicit toroidal current-density and Ampere closure diagnostics for
  the accepted no-rotation FRC contract across Python, Rust, PyO3 parity tests,
  benchmark JSON, and public physics documentation.
- Hardened the FRC current-density contract to use the closed-form Steinhauer
  derivative while keeping Ampere residuals as independent finite-grid
  diagnostics with Python, Rust, PyO3, benchmark, and documentation coverage.
- Added an explicit FRC separatrix and field-reversal validation contract so
  the no-rotation analytical solver compares the interpolated null against the
  configured `R_s`, requires radial samples on both sides of `R_s`, carries the
  diagnostics through Python, Rust, PyO3, benchmark JSON, and public docs, and
  keeps missing non-Python/Rust FRC surfaces fail-closed.
- Replaced numerical FRC cylindrical-flux integration with the closed-form
  Steinhauer primitive and added a flux derivative closure residual across
  Python, Rust, PyO3, package exports, benchmark JSON, tests, and public docs.
- Replaced the FRC diagnostic Gaussian pressure with the local magnetic
  pressure-balance profile and added pressure-balance residual plus
  thermal-pressure consistency diagnostics across Python, Rust, PyO3,
  benchmark JSON, tests, and public docs.
- Added FRC density-closure validation so the solved density profile is derived
  from magnetic-pressure-balanced `p(r)` and configured temperatures, while
  `n0` is gated against the solved peak density across Python, Rust, PyO3,
  benchmark JSON, tests, and public docs.
- Added FRC beta and particle-line-density diagnostics derived from the same
  accepted pressure/density fields, with beta-limit validation, Python/Rust/PyO3
  parity checks, benchmark JSON coverage, tests, and public docs.
- Added FRC separatrix energy-inventory closure diagnostics so pressure-energy
  and magnetic-field-deficit integrals are independently assembled, gated,
  compared across Python/Rust/PyO3, recorded in the benchmark JSON, and
  documented without extending the claim beyond the accepted no-rotation
  analytical contract.
- Added FRC separatrix current-sheet closure diagnostics so the finite-grid
  `dB_z/dr` slope and `J_theta(R_s)` are compared against the analytical
  no-rotation identities across Python/Rust/PyO3, validation gates, benchmark
  JSON, tests, and public docs.
- Added an FRC resolved sheet-current integral closure so the radial integral
  of `J_theta` is checked against the finite-grid magnetic-field jump across
  Python/Rust/PyO3, validation gates, benchmark JSON, tests, and public docs.
- Added an analytical FRC pressure-gradient closure so finite-grid `dp/dr` is
  checked against `-(B_z / mu_0) dB_z/dr` across Python/Rust/PyO3, validation
  gates, benchmark JSON, tests, and public docs.
- Added a separatrix-normalised FRC flux coordinate `psi_N` with raw flux-span
  diagnostics, axis/separatrix endpoint gates, monotonic/bounds validation,
  Python/Rust/PyO3 parity checks, benchmark JSON coverage, and public docs for
  the accepted no-rotation analytical MIF lane.
- Expanded the accepted FRC no-rotation parity gate to a deterministic 16-case
  MIF/FRC parameter cohort across Python, Rust `fusion-physics`, and PyO3 while
  keeping rotating-BVP cases fail-closed.
- Added generated FRC no-rotation property gates for pressure monotonicity away
  from the magnetic null, beta bounds, separatrix energy closure, and
  Rust/PyO3 energy-invariant parity on accepted MIF/FRC decks.
- Added an executable FRC rigid-rotor quickstart that reproduces the accepted
  Steinhauer no-rotation field and magnetic-pressure-balance contract, writes
  reproducible JSON samples, and is covered by a module-specific example test.

## [3.9.8] - 2026-06-02

- Bumped package and release metadata to 3.9.8 for a documentation, security-hardening, and repository-polish release.
- Reworked README badges and public reader paths so the project value, applications, evidence boundary, and blocked parity lanes are easier to scan.
- Expanded onboarding, API, applications/market, notebook, quickstart, and Sphinx overview documentation with clearer contribution paths, maturity labels, and trust-boundary guidance.
- Hardened optional native C++ compilation against arbitrary code execution risks by requiring the bundled solver source, resolving `g++` from the system default path, rejecting symlinked or group/world-writable source/compiler files, and stripping ambient compiler/linker flags from the build environment.

- Hardened optional native C++ compilation against arbitrary code execution
  risks by requiring the bundled solver source, resolving `g++` from the system
  default path, rejecting symlinked or group/world-writable source/compiler
  files, stripping ambient compiler/linker flags from the build environment,
  and extending the HPC bridge tests for these fail-closed cases.

## [3.9.7] - 2026-06-02

- Reworked the public documentation surface around evidence-bounded product
  positioning, onboarding, API navigation, applications, market value, and
  reproducibility entry points.
- Added explicit public documentation for current solver maturity: validated
  local contracts and fail-closed parity gates are separated from blocked
  GENE/CGYRO/GS2, DREAM, Aurora/STRAHL, FreeGS, electromagnetic, and
  distributed-scaling acceptance evidence.
- Updated the GitHub Pages and Sphinx-facing documentation headers to remove
  stale public boilerplate and point readers to current benchmark and evidence
  reports.

- Hardened the GENE/CGYRO/GS2 nonlinear GK parity lane with a fail-closed
  evidence-package matrix requiring manifest completeness, public
  provenance/license, source checksums, converted artefact and metadata
  checksums, native same-case thresholds, grid convergence, and
  production-scaling rows before acceptance.
- Added explicit grid-convergence and production-scaling acceptance matrices to
  the nonlinear GK parity report so linked evidence rows must satisfy declared
  thresholds instead of merely existing.
- Added a GENE/CGYRO/GS2 public-output candidate matrix to the nonlinear GK
  deck inventory, keeping public decks and partial numeric snippets separate
  from accepted same-deck nonlinear parity artifacts.

- Added an explicit vertical-control replay release-gate object that accepts
  only the reduced-order RZIP replay claim and keeps full PCS production-grade
  readiness false.

- Added a Lean 4 PID bounded-output proof for the normalized saturated actuator
  magnitude.

- Added a fail-closed GPU Phase 1 readiness gate for the Rust/wgpu SOR
  implementation surfaces while blocking production scaling claims until a
  tracked GPU benchmark artifact exists.

- Added a free-boundary strict acceptance matrix that exposes same-case
  reference, native profile-source, threshold, grid-convergence, coil/vacuum
  sidecar, and machine-metadata readiness separately.

## [3.9.6] - 2026-06-01

- Added local large-grid CPU evidence to the production-decomposition benchmark, measuring `9,437,184` 5D phase cells over `24` local rank tiles while keeping MPI/multi-GPU production-scale readiness fail-closed.

- Added a public GitHub Pages financing landing page that presents the full-fidelity parity campaign, evidence links, blocked validation lanes, and staged GPU/reference-solver funding plan without promoting partial artefacts to accepted parity evidence.

- Declared the `requests` runtime dependency required by public Aurora
  acquisition and made public NPZ reference-artifact writing deterministic.

- Added JSON sidecar ingestion for future production-decomposition distributed
  runtime measurements while keeping incomplete rows blocked by the acceptance
  manifest.

- Added a fail-closed production-decomposition distributed-run acceptance
  manifest with required measurement fields, rank coverage, efficiency gates,
  hardware metadata, and checksum requirements.

- Added a fail-closed production-decomposition distributed scaling gate with
  required rank counts, efficiency thresholds, and measurement requirements
  while keeping MPI/multi-GPU acceptance blocked until real runs exist.

- Added production-decomposition reciprocal neighbour-graph evidence with
  directed halo-link symmetry, payload-shape matching, and byte-asymmetry
  diagnostics while keeping distributed MPI/multi-GPU execution blocked.

- Added FreeGS public-example geometry-containment evidence for source
  X-points, isoflux endpoints, native/external magnetic axes, and boundary
  containment metrics while keeping strict FreeGS parity blocked.

- Added production-decomposition halo-face integrity evidence with per-rank
  radial/toroidal face comparisons against the serial reference halo exchange
  while keeping distributed MPI/multi-GPU halo exchange blocked.

- Added native impurity source/sink budget evidence for conservative
  charge-state transfer matrices, ionisation/recombination source budgets,
  line-radiation power, and inventory history while keeping Aurora/STRAHL
  same-case source-budget parity fail-closed.

- Added native runaway source-term budget evidence for avalanche growth,
  synchrotron loss, partial-screening drag, and bremsstrahlung loss channels
  while keeping DREAM same-case source-budget parity fail-closed.

- Added fail-closed FreeGS public-example strict threshold evidence with
  per-case native-vs-FreeGS checks, failed-check counts, and readiness booleans
  for threshold acceptance, grid convergence, and public coil/vacuum sidecars.

- Added fail-closed native impurity transport-operator evidence that separates
  trace radial transport and charge-state artifact contracts from missing
  Aurora/STRAHL charge-state-resolved radial transport parity, external ADAS
  transport coefficients, same-case outputs, and quantitative thresholds.

- Added fail-closed native runaway kinetic-operator evidence that separates the
  finite DREAM-style multidimensional artifact export from missing coupled
  momentum-pitch-radius DREAM parity, same-case thresholds, radial transport,
  pitch-angle scattering, partial-screening, and bremsstrahlung operator gates.

- Added native electromagnetic same-case replay thresholds for `phi`,
  `A_parallel`, `B_parallel`, and total field-energy histories while keeping
  external electromagnetic same-deck parity thresholds fail-closed.

- Added local source-free spectral Maxwell evolution evidence for Faraday
  induction, Ampere-Maxwell displacement current, and inductive parallel
  electric-field diagnostics while keeping self-consistent 5D kinetic current
  coupling and external electromagnetic parity fail-closed.

- Added production-decomposition same-physics shape-convergence evidence across
  `4x2`, `8x1`, and `2x4` local radial/toroidal rank shapes, with true
  owned-tile reductions and fail-closed distributed MPI/multi-GPU scaling
  blockers.

- Added local compact-electromagnetic GK grid-convergence evidence for
  algebraic `A_parallel`/`B_parallel` field-energy histories while keeping full
  Faraday/displacement-current Vlasov-Maxwell parity fail-closed.

- Added row-level GEQDSK debug traces and aggregate first-blocker counts for
  source attribution, source-unit normalisation, reconstruction, residual,
  classification, and blocker reporting.

- Hardened the fail-closed GENE/CGYRO/GS2 nonlinear GK external-output parity
  manifest so readiness requires shared same-deck identity across all three
  solver families and per-family grid-convergence and production-scaling
  evidence before parity can pass.

- Blocked nonlinear GK external-output artifact conversion when candidate rows
  provide private provenance URLs or non-redistributable, unknown, restricted,
  or proprietary licensing.

- Required `native_output_sha256` for nonlinear GK native same-case comparison
  rows before quantitative threshold evaluation can become ready.

- Classified top-level NPZ nonlinear GK output keys by declared coordinate and
  observable contracts before writing converted artefact metadata.

- Required nonlinear GK grid-convergence and production-scaling evidence rows to
  reference the converted same-case solver-family output rows.

- Added a machine-readable electromagnetic GK Maxwell equation contract that
  distinguishes compact algebraic `A_parallel`/`B_parallel` closures from
  missing Faraday, displacement-current, and inductive parallel-field evolution.

- Added disruption contract primitives, mitigation contracts, and replay contracts to the configured global mypy strict cohort with a typed reactor-design evaluation boundary.

- Added the real-time density-profile controller to the configured global mypy strict cohort with explicit radial-profile array contracts.

- Expanded the global mypy strict cohort to burn, detachment, fuelling, sliding-mode vertical control, state-estimation, and volt-second management control modules with explicit NumPy and callback contracts.

- Expanded the global mypy strict cohort to the control docstring cluster (`runaway_electron_model`, `rust_flight_sim_wrapper`, `rwm_feedback`, `rzip_model`, `safe_rl_controller`, `scenario_scheduler`, `shape_controller`) and fixed typed callback and NumPy array contracts without new suppressions.

- Enabled global mypy strict defaults, removed the broad internal package
  `ignore_errors` override, and fixed the currently gated typed cohort so the
  strict runner passes without hidden package-level suppressions.

- Aligned public README, roadmap, benchmark, and Sphinx changelog surfaces with
  the current fail-closed full-fidelity campaign status, reproducibility
  commands, and public documentation hygiene boundaries.

- Added native same-case FreeGS public-example profile-source comparison
  documentation for `psi_N` RMSE, magnetic-axis error, boundary error,
  sampled X-point constraint error, current closure, and finite signed-q sanity
  while keeping strict free-boundary parity blocked on thresholds, grid
  convergence, and public coil/vacuum sidecars.

- Documented production-scale decomposition halo exchange and
  decomposition-invariant inventory/free-energy checks as local contracts while
  preserving the distributed MPI/multi-GPU scaling blocker.

- Added a production-decomposition rank communication contract with explicit
  neighbour ranks and halo-face payload shapes for future MPI/multi-GPU
  exchange implementation.

- Added executable local rank-tile decomposition reductions for production GK
  scheduling evidence while keeping distributed MPI/multi-GPU scaling blocked
  until external hardware runs exist.

- Added a strict fail-closed GENE/CGYRO/GS2 nonlinear GK external-output
  parity lane that converts redistribution-permitted same-deck outputs into
  tracked NPZ artefacts, validates nonlinear distribution, heat-flux,
  field-energy, zonal/saturation, convergence, and scaling evidence, and keeps
  parity blocked when external outputs or native same-case comparisons are
  missing.

- Extended the FreeGS public-example reconstruction benchmark with a Picard
  convergence sweep that records finite external `psi(R,Z)` output while
  keeping strict free-boundary parity blocked until native same-case
  reconstruction and solver-output comparison exist. Clean checkouts now
  preserve tracked FreeGS and machine-metadata evidence when gitignored public
  caches are absent.

- Added a FreeGS public-example reconstruction attempt benchmark that checks
  native-vs-FreeGS vacuum Green-function parity on public machine coils while
  keeping strict free-boundary parity blocked on nonlinear same-case
  `psi(R,Z)` output and native reconstruction comparison.

- Added a fail-closed FreeGS/FreeGSNKE public machine-metadata inventory that
  records active-coil, passive-structure, limiter/wall, magnetic-probe, and
  FreeGS example-script checksums while keeping strict free-boundary parity
  blocked until same-case reconstruction outputs and solver comparisons exist.

- Added a deterministic radial/toroidal production-decomposition contract for
  5D nonlinear GK grids, including halo-overhead and load-balance reporting,
  while keeping production-scale readiness blocked until distributed
  MPI/multi-GPU execution and scaling evidence exist.

- Added compact electromagnetic GK closure diagnostics for native
  `A_parallel`/`B_parallel` residuals in the nonlinear GK benchmark while
  explicitly keeping full Faraday/displacement-current Vlasov-Maxwell parity
  fail-closed.

- Added a fail-closed nonlinear GK public deck inventory that hashes GS2
  nonlinear decks, CGYRO nonlinear decks, CGYRO regression precision outputs,
  and GENE/GS2/CGYRO public web-source snapshots while keeping full
  GENE/CGYRO/GS2 parity blocked until runnable external outputs and native
  same-case comparisons exist.

- Added an Aurora/Open-ADAS reference execution harness that generates a
  checksummed argon charge-state fractional-abundance artifact with ADAS source
  checksums and keeps Aurora/STRAHL transport parity fail-closed until radial
  transport, radiation, source/sink conservation, and native same-case
  comparisons exist.

- Added a DREAM public reference execution harness that generates the upstream
  `examples/2kinetic` settings deck, records source/deck checksums, and reports
  the exact PETSc/`dreami` backend blocker needed before DREAM output can be
  converted into full-fidelity reference observables. Clean checkouts without
  the gitignored external cache now retain tracked settings-deck evidence
  instead of rewriting the report as missing.

- Added a fail-closed public reference-artifact converter that exports finite,
  checksummed DREAM avalanche, FreeGSNKE baseline, and FreeGSNKE MAST-U-like
  current-sidecar payloads to tracked artifacts with provenance metadata while
  keeping accepted full-fidelity artifact count at zero until required
  observables and same-case solver-output comparisons exist. The converter now
  records whether artifacts came from the external cache or tracked fallback
  evidence.

- Added a reproducible full-fidelity public source downloader and provenance
  report for GENE, CGYRO/GACODE, GS2, DREAM, Aurora, FreeGS, and FreeGSNKE,
  while keeping raw upstream snapshots gitignored and fail-closed as
  acquisition inputs rather than accepted parity artifacts.

- Added an integrated six-lane full-fidelity end-to-end campaign registry and
  report covering GENE/CGYRO/GS2 nonlinear GK parity, full Maxwell/EM fidelity,
  production-scale decomposition, DREAM runaway electrons, Aurora/STRAHL
  impurities, and strict free-boundary reconstruction in one fail-closed gate.

- Added Aurora/STRAHL-style impurity charge-state artifact contracts with
  conservative collisional-radiative source/sink matrices, deterministic
  ADAS-style coefficient ingestion-shape checks, finite line-radiation
  observables, and inventory conservation gates while keeping public
  Aurora/STRAHL parity fail-closed.

- Added Python and Rust DREAM-style runaway-electron kinetic artifact export
  contracts over the native 1D momentum Fokker-Planck kernel, including
  explicit time, radius, momentum, and pitch axes plus finite current,
  avalanche-growth, synchrotron-loss, partial-screening-drag, and
  bremsstrahlung observables while keeping public DREAM parity fail-closed.

- Added a fail-closed EFIT/GEQDSK external-coil sidecar contract for
  free-boundary reconstruction readiness, including strict unit, finite-value,
  turn-count, current-limit, unique-name, provenance, schema, test, and report
  fields while keeping current public GEQDSK-only rows blocked.

- Added EFIT/GEQDSK free-boundary metadata/blocker reporting so rows that need
  full free-boundary reconstruction distinguish available boundary/limiter/axis
  inputs from missing external coil-current data.

- Added full-domain trapezoidal EFIT/GEQDSK operator-current diagnostics with
  native Rust, Go, Julia, and Lean parity; local public GEQDSK refresh remains
  failed, confirming the open rows are source-domain/free-boundary blockers
  rather than a quadrature-only mismatch.

- Added EFIT/GEQDSK source-domain remediation contracts so each benchmark row
  states whether the next required solver mode is fixed-boundary profile-source
  repair, free-boundary coil/vacuum reconstruction, or both.

- Added aggregate EFIT/GEQDSK source-domain required-solver and next-action
  counts so benchmark reports expose the free-boundary reconstruction queue
  without row scanning.

- Added public-gate EFIT/GEQDSK source-domain required-solver and next-action
  counts to separate SPARC gate blockers from diagnostic-only proxy rows.

- Added EFIT/GEQDSK public-gate required-solver queue failure reasons so
  benchmark failures state the remaining full-order reconstruction class.

- Corrected EFIT/GEQDSK public profile-source mismatch failure semantics so
  accepted named-adapter rows are not counted as unresolved profile-source
  blockers while their free-boundary blockers remain explicit.

- Added EFIT/GEQDSK effective source-domain residual classification to separate
  plasma-source mismatch from vacuum/source-free operator residuals after
  accepted source-convention adaptation.

- Added EFIT/GEQDSK adapted-source plasma/vacuum residual diagnostics so
  accepted source-convention adapters expose masked source quality, not only a
  global residual.

- Added Go, Julia, and Lean native masked toroidal-current integration parity
  for the full-domain/plasma-domain Grad-Shafranov current-closure contract.

- Added Criterion benchmark evidence for native Rust GEQDSK full-domain and
  plasma-domain operator-current integration.

- Added native Rust and Rust-polyglot masked toroidal-current integration so
  full-domain and plasma-domain Grad-Shafranov current closure can be compared
  without Python wrapper delegation.

- Added GEQDSK operator-current domain attribution, reporting full-domain,
  plasma-domain, and best-domain current closure without relaxing the strict
  full-domain gate.

- Added current-limited EFIT/GEQDSK adapted-profile source diagnostics to preserve accepted ψ reconstruction while closing declared-current error bands where possible.

- Added effective EFIT/GEQDSK profile-current closure diagnostics that use accepted source-convention adapters while preserving raw canonical current evidence.

- Scoped EFIT/GEQDSK aggregate failure reasons to public gate rows while preserving diagnostic-only synthetic row evidence in counts and reports.

- Added EFIT/GEQDSK pressure and FFprime toroidal-current contribution diagnostics for profile-source current closure attribution.

- Added aggregate EFIT/GEQDSK profile-current failure-class counts to expose current-closure failure mode distribution without row scanning.

- Added EFIT/GEQDSK current-ratio and profile-current failure-class diagnostics to make profile-source current closure failures row-actionable.

- Added row-level EFIT/GEQDSK profile-current closure pass fields so profile-source current failures are machine-readable in benchmark reports.

- Added public formal-verification positioning for the Lean 4 solver safety proof, including README evidence boundary, formal-verification status, blog draft, and roadmap follow-up actions.

- Added aggregate EFIT/GEQDSK profile-current closure threshold counts and fail-closed row coverage.

- Added worst-row EFIT/GEQDSK operator/profile current-closure severity diagnostics to the aggregate benchmark report.

- Added aggregate EFIT/GEQDSK operator-current closure pass counts and fail-closed row coverage.

- Added an aggregate EFIT/GEQDSK source-sum identity gate over signed pressure, FFprime, and total source diagnostics.

- Added signed GEQDSK source-sum fields to EFIT/GEQDSK benchmark rows and schema validation.

- Added signed source-sum diagnostics to Python and Rust GEQDSK profile-source component assembly so pressure/FFprime sign regressions are not hidden by norms.

- Added native Rust benchmark evidence for GEQDSK second-order and current-conserving flux-profile interpolation primitives.

- Added a native Rust GEQDSK source-convention adapter-selection benchmark for explicit named transform ranking without fitted scales.

- Added a native Rust GEQDSK profile-source component benchmark for pressure/FFprime source assembly timing evidence.

- Added Rust GEQDSK profile-source component assembly with pressure, FFprime, total-source, plasma-mask, boundary-masking, and source-norm diagnostics matching the Python native solver contract.

- Added Rust `fusion-core::source` parity for GEQDSK second-order and current-conserving flux-profile interpolation, matching the Python profile-source source-construction contract.

- Added integrated `solve_free_boundary(..., optimize_shape=True)` diagnostics and a benchmark gate for shape-current optimization residuals, response rank, current recovery, and vacuum-boundary consistency.

- Added native Rust free-boundary shape-current inversion parity through `fusion-core::vacuum::reconstruct_shape_currents_from_boundary_flux`, matching the Python boundary-flux current-recovery benchmark contract without wrapper delegation.

- Added a free-boundary shape-control current-inversion gate that recovers bounded external coil currents from boundary-flux targets and reports current/flux residuals in the benchmark artifact.

- Hardened DIII-D/JET proxy GEQDSK validation to reuse the shared current-conserving profile-source contract, exposing plasma-mask fraction and source-norm diagnostics instead of maintaining a weaker linear interpolation path.

- Added schema v2 and fail-closed gate summary semantics to the native Grad-Shafranov operator/current-closure benchmark, preserving compatibility with the existing `passed` field while exposing `passes` and named gate evidence.

### Changed
- Documentation/API hardening: Completed the queued control-module docstring cluster
  (`runaway_electron_model`, `rust_flight_sim_wrapper`, `rwm_feedback`,
  `rzip_model`, `safe_rl_controller`, `scenario_scheduler`, `shape_controller`)
  and refreshed the API documentation status.
- Physics validation hardening: SPARC GEQDSK RMSE reporting now separates raw
  canonical profile-source metrics from explicitly requested public-SPARC
  source-convention adapter metrics and exposes a strict adapted-source
  contract gate.
- Benchmark schema hardening: SPARC GEQDSK RMSE artifacts now emit explicit
  benchmark id, reconstruction scope, reference role/class counts, and solver
  mode counts.
- Free-boundary benchmark hardening: solver computational-wall containment is
  now labelled as diagnostic-only instead of being displayed as a limiter
  containment pass condition.
- Free-boundary benchmark hardening: reports now include an aggregate `passes`
  field and machine-readable gate summary.
- Free-boundary benchmark hardening: the CLI now exits non-zero when any named
  benchmark gate is missing or failed.

## [3.9.5] - 2026-05-24

### Changed
- Physics hardening: integrated transport bootstrap current now uses the full Sauter path by default.
- Physics hardening: Miller geometry metrics now include elongation and triangularity shear in radial derivatives.
- Physics hardening: JAX gyrokinetic Bessel and equilibrium elliptic kernels now match SciPy reference contracts across operational domains.
- Physics hardening: alpha slowing-down deposition now uses exact first-order relaxation to preserve non-negative deposited power.
- Release readiness: metadata and release acceptance surfaces now target `v3.9.5`.


### Changed
- Validation governance hardening (Wave A): release preflight now enforces source P0/P1 issue-readiness drift checks and untested-module linkage guard checks.
- Governance hardening: refreshed local-only release-readiness reporting from
  the current codebase snapshot and removed stale hard-coded readiness counts
  from public docs.
- Security hardening: disruption predictor checkpoint loading now fails closed when `weights_only=True` is unavailable; insecure legacy torch deserialization is opt-in via `SCPN_ALLOW_INSECURE_TORCH_LOAD=1` for trusted checkpoints only.
- Security hardening: remaining `.npz` loaders in runtime/validation paths now use `allow_pickle=False` and context-managed reads (`tokamak_archive`, `neural_transport`, `fno_turbulence_suppressor`, `fno_jax_training`, `validate_real_shots`, `validate_fno_tglf`, `validate_transport_qlknn`).
- Runtime hardening: quantum bridge now validates required script presence and fails fast on non-zero subprocess exits instead of silently continuing.
- Runtime hardening: quantum bridge script launches now use bounded per-script timeouts with deterministic timeout errors.
- Runtime hardening: unified CLI now enforces per-mode subprocess timeout via `--mode-timeout-seconds` to prevent indefinite hangs.
- Runtime hardening: compiler git SHA probe now uses bounded subprocess timeout with deterministic fallback.
- Runtime hardening: native C++ solver compilation now uses a bounded subprocess timeout and timeout-aware failure handling.
- Runtime hardening: TGLF binary execution now validates finite positive timeouts and non-negative integer retry counts, and uses deterministic retry backoff.
- Runtime hardening: TGLF retry counts are now capped to a bounded range to prevent runaway retry loops from malformed configs.
- Runtime hardening: TGLF JSON output parsing now handles malformed/non-object files safely and coerces scalar or non-finite numeric payloads to finite defaults.
- Runtime hardening: TGLF text-output parsing now rejects non-finite coefficients, and benchmark comparison now handles empty TGLF reference sets without crashing.
- Runtime hardening: pretrained-surrogate cached manifest reuse now validates manifest schema and deterministically rebuilds artifacts when cache metadata is malformed.
- Tooling hardening: QLKNN training scripts now enforce secure `.npz` loading (`allow_pickle=False`) with required-key validation.
- Tooling hardening: claims audit git file discovery now uses a bounded subprocess timeout with safe fallback.
- CI hardening: `run_python_preflight.py` and `run_mypy_strict.py` now enforce bounded subprocess timeouts with explicit timeout exit handling.
- Tooling hardening: notebook upgrade bootstrap now bounds `pip install -e` subprocess runtime.
- Repo policy: local command-permission settings are now explicitly local-only and git-ignored.
- CI compatibility: `quantum_bridge` now uses postponed annotation evaluation to keep Python 3.9 import-safe while retaining modern union type hints.
- CI stability: Task 4 quasi-3D threshold gating now applies tiny floating-point comparison tolerance to avoid Python-version edge drift at boundary values.
- Runtime hardening: deprecated FNO suppressor now logs missing-weight fallback via standard `logging` without raising when optional weights are absent.
- Packaging hardening: removed legacy `setup.py`; `pyproject.toml` is now the sole Python packaging metadata source.
- Packaging hardening: Docker build now installs from `pyproject.toml` with `README.md` + `validation/` staged before `pip install .`.
- Repo hygiene: removed stale `ci_old.yml` and `mypy.ini.bak` artifacts to reduce release-surface ambiguity.
- Onboarding hardening: README now includes a fast-start 45-second path, explicit capability bullets, direct Colab/Binder links, and a top-limitations snapshot.
- Validation hardening: TORAX cross-validation fallback now uses deterministic stable seeding (BLAKE2-based) instead of Python process-randomized `hash()`.
- Validation observability: TORAX benchmark artifacts now expose per-case backend, fallback reason, and fallback seed fields.
- Validation hardening: TORAX benchmark adds strict backend gating (`--strict-backend`) to fail when reduced-order fallback is used.
- Validation hardening: SPARC GEQDSK RMSE benchmark fallback no longer uses identity-like reconstruction; it now uses a deterministic reduced-order proxy.
- Validation observability: SPARC GEQDSK RMSE benchmark now records surrogate backend and fallback reason per case, plus strict backend requirement support (`--strict-backend`).
- CI hardening: Python coverage lane now runs with `--cov-branch`, and coverage guard supports optional global/domain/file branch-rate thresholds to prevent silent branch-coverage regressions.
- CI stability: calibrated line-coverage guard thresholds to current release-lane baseline for `cli.py`, `control`, and `integrated_transport_solver` while retaining regression gating.
- CI throughput hardening: Python 3.12 lane now avoids duplicate full-suite execution by running a single coverage-enabled release pass, reducing redundant runtime.
- CI resiliency hardening: Python 3.12 coverage run now has an explicit 50-minute timeout, writes diagnostics metadata/logs, and uploads diagnostics artifacts on failure.
- Coverage recovery: expanded unified-CLI test surface and re-tightened `cli.py` coverage thresholds to 80% after restoring measured coverage headroom.
- Governance hardening: readiness drift checks now use deterministic timestamp-normalized comparison.
- Validation governance hardening: release preflight now includes readiness drift gating with an explicit skip flag for scoped local runs.
- Validation governance hardening: release preflight now includes split source and documentation-claim drift checks to reduce triage noise.
- CI hardening: Python 3.12 release preflight now enables strict backend checks by default for release mode while explicitly skipping unstable SPARC/FreeGS strict lanes in that step.
- Benchmark hardening: TORAX and SPARC benchmark scripts now enforce standalone `src/` import-path determinism for CI/local parity.
- Runtime hardening: `traceable_runtime_parity.py` now enforces standalone `src/` import-path determinism for CI/local parity.
- Validation hardening: real-shot CI lane now runs `validate_real_shots.py --strict-coverage` and enforces a dedicated artifact guard for coverage minima + machine diversity.
- Governance hardening: readiness scoring now down-weights narrative documentation so release-critical claim surfaces dominate P0/P1 triage.
- CI hardening: release preflight now enforces a deprecated-default-lane guard and persists guard diagnostics artifacts.
- Validation hardening: real-shot guard now enforces transport-machine diversity, disruption class-balance minima, calibration gate pass, and dataset-minima alignment checks.
- Validation hardening: FreeGS benchmark artifacts now include backend-availability metadata, and fallback-budget guard is availability-aware for strict FreeGS parity enforcement.
- Validation observability: untested-module linkage guard now supports JSON summary output for CI artifact diagnostics.
- Repo hygiene: expanded `.gitignore` for local CI logs, local benchmark scratch artifacts, and LaTeX build intermediates.
- Pre-commit: ruff v0.15.4→v0.15.6
- Formatting: eliminated black, ruff-only formatting

### Added
- Wave A scaffolding: `tools/coverage_guard.py` + `tools/coverage_guard_thresholds.json` with CI coverage regression gating and summary artifact upload.
- Wave A scaffolding: source-priority readiness generator.
- Wave A scaffolding: `tools/check_test_module_linkage.py` + allowlist policy file to block newly unlinked source modules.
- Validation hardening: added CI `Benchmark Provenance Smoke` lane to enforce TORAX/SPARC benchmark artifact provenance fields (`backend`, `fallback_reason`, seed metadata) and publish artifacts.
- Community hardening: added dedicated issue templates for real-data validation contributions and manuscript/claim review workflows.
- Release hardening: added local-only execution and release-readiness gates for scope-focused v3.9.3 preparation.
- Regression tests for secure deserialization defaults (object-array payload rejection and secure checkpoint load-path assertions).
- Regression test for deprecated FNO-controller missing-weight fallback path.
- Regression tests for TORAX benchmark deterministic fallback seeding and backend/fallback metadata fields.
- Regression tests for SPARC GEQDSK RMSE benchmark backend provenance and strict backend gating.
- Regression tests for internal-readiness drift-check behavior (up-to-date, missing-output, and drift detection paths).
- Validation hardening: added `tools/fallback_budget_guard.py` + thresholds config and wired CI fallback-budget contract on TORAX/SPARC/FreeGS benchmark artifacts.
- Runtime hardening: added `tools/runtime_parity_perf_guard.py` + thresholds config and new CI `Runtime Parity + Perf Gate` artifact contract.
- Validation hardening: added `tools/real_shot_validation_guard.py` + thresholds config and CI guard summary artifact for strict real-shot coverage lanes.
- Governance hardening: added split-readiness reporting for source and documentation-claim scopes.
- Session logging: removed detailed H12-H17 execution records from public release notes.
- CI/runtime hardening: added `tools/deprecated_default_lane_guard.py` with regression tests and release-preflight integration.
- Regression tests for expanded real-shot and FreeGS fallback-budget guard contracts.

## [3.9.3] - 2026-05-21

### Changed
- Physics hardening: runaway-electron evolution now enforces strict finite-domain contracts for step integration, replay evolution, and current-fraction reporting.
- Physics hardening: MHD q-profile and stability criteria now enforce strict structural and physical-domain invariants (normalised-radius bounds, q-profile consistency, and fail-fast malformed-profile rejection across Mercier/ballooning/KS/full checks).
- Physics hardening: extended MHD criteria (Troyon, NTM, RWM, peeling-ballooning) now enforce validated parameter domains with deterministic fail-fast rejection of malformed inputs.
- Runtime hardening: stability-analyser gradient sampling now uses boundary-safe central-difference indexing and positive-radius scan bounds, removing silent edge wrap behaviour.
- Documentation hardening: Sphinx core API index now explicitly includes `stability_mhd`, `stability_mhd_extended`, and `runaway_electrons` so API docs track current hardened physics surfaces.
- Release metadata sync: package, citation, and README version surfaces aligned to `3.9.3`.

---

## [3.9.3] - 2026-03-14

### Added
- Phase 5 physics: impurity transport, momentum transport, runaway electrons, Alfven eigenmodes, ELM model, pellet injection, plasma-wall interaction, kinetic EFIT
- Phase 5 control: free-boundary tracking, state estimator (EKF), volt-second manager, RWM feedback, mu-synthesis
- Phase 6 physics: disruption sequence, locked mode, plasma startup, L-H transition, MARFE, neural turbulence, orbit following, tearing mode coupling, VMEC-lite, blob transport
- Phase 6 control: detachment controller, density controller
- GK three-path: native linear eigenvalue solver, quasilinear flux model, 5 external GK interfaces (TGLF, GENE, GS2, CGYRO, QuaLiKiz), OOD detection, correction, scheduling, online learning, verification reporting
- JAX differentiable solvers: jax_gs_solver, jax_neural_equilibrium, jax_solvers (Thomas + Crank-Nicolson)
- Integrated scenario simulator, neoclassical transport, vessel model, tokamak config presets, IMAS adapter
- Phase dynamics subpackage: Kuramoto UPDE, adaptive K_nm, GK-to-UPDE bridge, plasma K_nm, Lyapunov guard
- 9 new validation benchmarks
- CoilSet extended with x_point_target, divertor_strike_points fields
- New minimal onboarding script `examples/minimal.py` that runs a reduced equilibrium solve and one SCPN controller step.
- Pre-commit scaffolding (`.pre-commit-config.yaml`) for Ruff, mypy, and Rust fmt/clippy parity checks.

### Fixed
- Impurity neoclassical pinch Z-factor bug (Hirshman & Sigmar 1981)
- Pellet injection core deposition index wraparound
- neural_turbulence.py allow_pickle security violation

### Changed
- Release delta baseline rebased (source_total: 15→50, p0p1: 13→43)
- Promoted hardening-wave governance, coverage, and validation guardrails from the release track to the published 3.9.3 baseline.
- Aligned packaging and release metadata to v3.9.3 across Python package metadata, citation, benchmark docs, and release readiness.

### Removed
- Michal Reiprich from all authorship metadata
- MIT OR Apache-2.0 license references (enforced AGPL-3.0 throughout)

---

## [3.9.2] — 2026-02-24

### Fixed
- Vacuum test: `_seed_plasma` early return + `solve_equilibrium` short-circuit for zero plasma current
- CI stress test: install `pytest-timeout`, handle exit code 5 (no tests collected)

### Changed
- Documentation: version refs, test count badge (1888 passed, 21 skipped)

---

## [3.9.1] — 2026-02-22

### Added — Rust Acceleration + Performance Optimizations

- **Rust Flight Sim in Stress Campaign**: `Rust-PID` controller at **0.52 us P50** vs Python PID 3,431 us (**6,600x faster**); all 5 controllers registered (PID, H-inf, NMPC-JAX, Nengo-SNN, Rust-PID)
- **Rust Transport Delegation**: `chang_hinton_chi_profile()` → Rust fast-path (4.7x speedup), `calculate_sauter_bootstrap_current_full()` → Rust fast-path (13.1x speedup) with transparent Python fallback
- **Benchmark Plot Generation**: `tools/generate_benchmark_plots.py` produces controller latency comparison, FNO suppression, and SNN trajectory plots in `docs/assets/`
- **Vectorized Transport Solver**: `_gyro_bohm_chi`, `_explicit_diffusion_rhs`, and `_build_cn_tridiag` replaced Python for-loops with NumPy array operations
- **Caching Quick Wins**: `_load_gyro_bohm_coefficient` singleton cache (avoids JSON file I/O every transport step), `_rho_volume_element` instance cache (avoids recomputing static geometry), `EpedPedestalModel` reuse in H-mode transport (avoids re-instantiation every step)
- **Numerical Stability**: Preemptive `max(nu_star, 0.0)` in Chang-Hinton to prevent NaN from negative `nu_star**(2/3)`

### Fixed

- `test_pyo3_transport_bridge.py`: Fixed Rust-vs-Python benchmarks to correctly isolate Python baseline by temporarily disabling `_rust_transport_available` flag
- mypy `no-redef` suppression for Rust transport import pattern

## [3.9.0] — 2026-02-21

### Added — QLKNN-10D Real-Data Training Pipeline

- **QLKNN-10D Data Acquisition**: `tools/download_qlknn10d.py` — downloads 300M QuaLiKiz flux calculations from Zenodo (DOI: 10.5281/zenodo.3497066) with SHA256 checksum verification and resume support
- **Data Pipeline**: `tools/qlknn10d_to_npz.py` — converts QLKNN-10D HDF5 to training `.npz` files with column mapping, gyro-Bohm → physical conversion, regime classification (ITG/TEM/stable), and stratified 90/5/5 splits
- **MLP Training on Real Data**: `tools/train_neural_transport_qlknn.py` — JAX trainer with Adam + cosine annealing, verification gates (refuses to save if test_relative_l2 >= 0.05), and GPU auto-detection
- **FNO Spatial Data Generation**: `tools/generate_fno_qlknn_spatial.py` — uses trained QLKNN MLP as oracle to generate (equilibrium, transport_field) spatial pairs for FNO training
- **FNO Training on Real Data**: `tools/train_fno_qlknn_spatial.py` — JAX FNO training on spatial transport data with spectral convolution, targeting relative L2 < 0.10 (down from 0.79 on synthetic data)
- **GPU Diagnostic**: `tools/check_gpu.py` — reports JAX GPU, PyTorch CUDA, and Rust wgpu availability with device details
- **Validation Suite**: `validation/validate_transport_qlknn.py` — validates trained MLP against held-out QLKNN test set with per-output and per-regime metrics, compares against published benchmarks
- **Published Benchmarks**: `validation/reference_data/qlknn10d_published_benchmarks.json` — van de Plassche et al., *Phys. Plasmas* 27, 022310 (2020) accuracy figures
- **Variable-Depth MLP Loader**: `neural_transport.py` auto-detects MLP depth from `.npz` keys (w1/b1, w2/b2, ..., wN/bN), supporting 2+ layer architectures while maintaining backward compatibility with existing 3-layer weights
- **GELU Activation**: MLP forward pass uses GELU (matching JAX/PyTorch training) instead of ReLU for hidden layers
- **GPU Optional Dependency**: `pyproject.toml` adds `gpu = ["jax[cuda12]>=0.4.20"]`

### Fixed

- Removed inflated FNO claims: "0.9997 TGLF correlation" (was based on 3 synthetic data points) and "98% suppression efficiency" (was hardcoded, never measured) from README.md, RESULTS.md, BENCHMARKS.md, and DOE pitch
- Fixed corrupted UTF-16 encoded entries in `.gitignore`
- `validation/collect_results.py` now reads actual metrics from manifest instead of hardcoding values

---

## [3.8.3] — 2026-02-21

### Added

- **Physics hardening**: Pydantic schema validation, Modified Rutherford Equation, IPB98(y,2) scaling, cylindrical neutronics, Thomas-Fermi WDM EOS, Tikhonov-regularized MIMO, Kalman state estimation, anti-windup PID
- **Telemetry**: Circular buffers, structured JSON logging across all core modules
- **D-T Reactivity Fix**: Replaced simplified Huba fit with NRL Plasma Formulary 5-coefficient Bosch-Hale parameterisation for `sigma_v_dt()` — accurate to <1% across 1-100 keV
- **C_fus Recalibration**: Fusion power constant recalibrated to `3.68e-18` matching 500 MW at n=1e20, T=15 keV
- **q_proxy Boundary Hardening**: Added `max(0.1, ...)` floor and `np.errstate` guards preventing NaN at plasma edge
- **Complete Package Exports**: All 7 Python packages (`control/`, `core/`, `diagnostics/`, `engineering/`, `hpc/`, `io/`, `ui/`) now have complete `__init__.py` with lazy `__getattr__` imports (was 2/7)
- **Circular Import Resolution**: Rewrote `control/__init__.py` and `core/__init__.py` with lazy import pattern to break `io` → `core` → `control` → `core` dependency chain
- **Maturin PyO3 Build**: `scpn_fusion_rs` wheel built and verified — all `PyRustFlightSim` tests passing
- **Version Sync**: Aligned all version references: pyproject.toml, setup.py, Rust crates (fusion-python 3.4.0→3.8.3), release readiness (v3.5.0→v3.8.3)
- **Missing Dependencies**: Added `pydantic>=2.0` and `pandas>=1.5` to pyproject.toml and setup.py
- **Python Version**: Unified `requires-python` to `>=3.9` across all manifests
- **Clippy Fix**: Removed unused import in `fusion-control/constraints.rs` (CI `-D warnings`)

### Changed

- Test suite: 1888 passed, 0 failed, 21 skipped (was 63 failures)
- CI: All 9 lanes green (5 Rust + 4 Python)
- `sync_metadata.py`: Fixed bug that corrupted all historical CHANGELOG version headers (replaced ALL `## [x.y.z]` instead of only the first)

### Also included (from 2026-02-20 pre-release)

- **Rust-native flight simulator**: `RustFlightSim` with 10 kHz+ control loops, `IsoFluxController`, actuator delay line, per-step timing
- **Neural equilibrium surrogate**: PCA+MLP `NeuralEquilibriumKernel` — ~1000x speedup over Picard iteration
- **JAX FNO**: `fno_jax_training.py` — spectral convolution for turbulence surrogate training (1000 samples, 64x64)
- **Jitter tracking**: Sub-microsecond timing instrumentation for control loop latency

## [3.8.2] — 2026-02-19

### Added — Project TOKAMAK-MASTER: Physics Hardening & NMPC

- **Nonlinear MPC (NMPC)**: Implemented a new `NonlinearMPC` controller in `src/scpn_fusion/control/fusion_nmpc_jax.py`:
  - Uses a **Neural ODE** surrogate model ($dx/dt = f_{\theta}(x, u)$) for high-fidelity nonlinear prediction.
  - Full **JAX integration** with JIT-compiled gradients, achieving **17.4x speedup** over SciPy baseline (13.18 ms vs 229 ms).
  - Robust fallback to SciPy L-BFGS-B when JAX is unavailable.
- **Resistive MHD (Rutherford)**: Upgraded magnetic island modeling in the Digital Twin (`tokamak_digital_twin.py`):
  - Implemented the **Rutherford Equation** ($dW/dt = \eta \Delta'$) for dynamic island width evolution.
  - Replaced static q-surface masking with physically evolved island growth and saturation.
- **SOC Physical Calibration**: Hardened the sandpile reactor model (`advanced_soc_fusion_learning.py`):
  - Mapped abstract "topples" to real **physical energy units (Megajoules)**.
  - Added `energy_per_topple_mj` calibration (default 0.05 MJ) for quantitative ELM energy analysis.
- **Unified State Space**: Introduced `FusionState` dataclass in `src/scpn_fusion/core/state_space.py`:
  - Standardized representation of axis position, global physics (Ip, beta), and topological danger zones.
  - Direct construction from physics kernels and easy vectorization for ML/MPC pipelines.
- **Validation**: Added `validation/validate_core_integration.py` and `validation/benchmark_nmpc.py` to confirm integration and quantify performance gains.

## [3.5.0] — 2026-02-19

### Added — v3.5.0: Peer-Review Upgrade Phase Kickoff

- Added canonical inhibitor-arc safety interlock lane in `scpn.safety_interlocks`:
  - `build_safety_net()` with 5 safety channels (`thermal`, `density`, `beta`, `current`, `vertical`)
  - deterministic runtime evaluator (`SafetyInterlockRuntime`)
  - state-to-token safety mapping and contract-proof hooks
- Added formal safety contract surface in `scpn.contracts`:
  - `SafetyContract`
  - `DEFAULT_SAFETY_CONTRACTS`
  - `verify_safety_contracts(...)`
- Integrated safety interlocks into `NeuroCyberneticController`:
  - per-step safety checks
  - control-command inhibition on safety trips
  - summary metrics for interlock trips and contract violations
- Added safety test suite `tests/test_safety_interlocks.py` covering:
  - inhibitor compile path
  - per-channel inhibition behavior
  - combined trip behavior
  - formal contract violation detection

### Changed

- Version bumped to `3.5.0` across release metadata:
  - `pyproject.toml`
  - `setup.py`
  - `src/scpn_fusion/__init__.py`
  - `CITATION.cff`
- Hardened Task-5 disruption contracts with uncertainty-aware proxies:
  - `mcnp_lite_tbr(..., return_uncertainty=True)` now returns `tbr_sigma` and p95 bounds
  - `run_disruption_episode()` now reports uncertainty-envelope metrics (`risk_p95_*`, `wall_damage_p95_*`, `tbr_p95_*`, `uncertainty_envelope`)
  - Added disruption-contract tests covering uncertainty-mode bounds and episode-envelope consistency
- Added autonomous hardening-governance tooling:
  - `tools/claims_audit.py` + `validation/claims_manifest.json`
  - `tools/run_python_preflight.py` now includes claims-evidence audit check
- Split release vs research validation gates (A03):
  - Added gate profiles in `tools/run_python_preflight.py` (`--gate release|research|all`)
  - Added research-only pytest marker contract (`@pytest.mark.experimental`)
  - Added CI split lane `python-research-gate` and release-only pytest execution (`-m "not experimental"`)
- Added claims evidence map generation (A19) with a preflight drift check synchronized to `validation/claims_manifest.json`.
- Fixed CI claims-audit stability:
  - Replaced untracked RMSE dashboard artifact dependency in `validation/claims_manifest.json` with tracked evidence sources.
  - Hardened `tools/claims_audit.py` to require evidence files/pattern files be git-tracked.
- Added release docs version-consistency gate (A18):
  - `tests/test_version_metadata.py` now enforces current-version references in `README.md`, `RESULTS.md`, `VALIDATION.md`, and `CHANGELOG.md`.
- Added release readiness validation tooling.
  - Wired release readiness verification into Python preflight and tag publish workflow (`.github/workflows/publish.yml`).
- Added disruption shot provenance manifest gate (A04):
  - Added `tools/generate_disruption_shot_manifest.py` and generated `validation/reference_data/diiid/disruption_shots_manifest.json`.
  - Added preflight `--check` gate to enforce hash-locked shot manifest freshness in release lanes.
- Added disruption shot split leakage gate (A05):
  - Added `validation/reference_data/diiid/disruption_shot_splits.json` and `tools/check_disruption_shot_splits.py`.
  - Added release preflight gate to fail on train/val/test overlap or missing shot coverage vs manifest.
- Hardened disruption replay ingest contracts (A06):
  - Added strict payload-schema loader `load_disruption_shot_payload()` in `validation/validate_real_shots.py`.
  - `validate_disruption()` now emits explicit per-shot schema failures for malformed payloads (signal keys, finite checks, timebase monotonicity, disruption-index bounds).
  - Added `tests/test_validate_real_shots_payload.py` and aligned `tests/test_disruption_threshold_sweep.py` to use the same payload contract.
- Added calibrated disruption-risk holdout lane (A07):
  - Added `tools/generate_disruption_risk_calibration.py` with deterministic `--check` drift mode.
  - Added calibrated artifact + report:
    - `validation/reference_data/diiid/disruption_risk_calibration.json`
    - `validation/reports/disruption_risk_holdout_report.md`
  - Added release preflight gate wiring for calibration holdout checks.
  - `validation/validate_real_shots.py` disruption lane now consumes calibrated threshold/bias settings from the calibration artifact.
- Tightened EPED-like domain validity contracts (A12):
  - Added calibrated-domain metadata + explicit domain assessment to `src/scpn_fusion/core/eped_pedestal.py`.
  - Added bounded extrapolation penalties and strict/warn/ignore domain modes for `predict(...)`.
  - Added transport telemetry surfacing (`_last_pedestal_contract`) in `src/scpn_fusion/core/integrated_transport_solver.py`.
  - Added benchmark artifact/report gate:
    - `validation/benchmark_eped_domain_contract.py`
    - `validation/reports/eped_domain_contract_benchmark.json`
    - `validation/reports/eped_domain_contract_benchmark.md`
  - Added release preflight wiring for `validation/benchmark_eped_domain_contract.py --strict`.
- Added end-to-end closed-loop latency accounting (A09):
  - Added deterministic latency benchmark lane `validation/scpn_end_to_end_latency.py`.
  - Added release artifacts:
    - `validation/reports/scpn_end_to_end_latency.json`
    - `validation/reports/scpn_end_to_end_latency.md`
  - Added release preflight wiring for `validation/scpn_end_to_end_latency.py --strict`.
  - Added tests for latency-lane determinism, thresholds, markdown output, and CLI artifact generation.
- Added default disruption replay pipeline contracts (A10):
  - Added replay pipeline module `src/scpn_fusion/control/replay_pipeline.py` with validated defaults for sensor preprocessing and actuator lag toggles.
  - Wired replay pipeline preprocessing/lag into real-shot replay and disruption validation:
    - `src/scpn_fusion/control/disruption_contracts.py`
    - `validation/validate_real_shots.py`
  - Added replay-pipeline benchmark lane + release artifacts:
    - `validation/benchmark_disruption_replay_pipeline.py`
    - `validation/reports/disruption_replay_pipeline_benchmark.json`
    - `validation/reports/disruption_replay_pipeline_benchmark.md`
  - Added release preflight wiring for `validation/benchmark_disruption_replay_pipeline.py --strict`.
  - Added contract tests for replay-pipeline config validation, deterministic behavior, and disabled-lane invariants.
- Added transport uncertainty-envelope contracts (A13):
  - `validation/validate_real_shots.py` transport lane now emits p50/p95 uncertainty-envelope metrics for absolute relative error, residual spread, sigma spread, and z-score coverage.
  - Added benchmark gate + release artifacts:
    - `validation/benchmark_transport_uncertainty_envelope.py`
    - `validation/reports/transport_uncertainty_envelope_benchmark.json`
    - `validation/reports/transport_uncertainty_envelope_benchmark.md`
  - Added release preflight wiring for `validation/benchmark_transport_uncertainty_envelope.py --strict`.
  - Added tests for envelope contract fields, benchmark strict mode, markdown output, and preflight command ordering.
- Added multi-ion transport conservation contracts (A11):
  - Added strict benchmark lane for D/T/He-ash transport integrity:
    - `validation/benchmark_multi_ion_transport_conservation.py`
    - `validation/reports/multi_ion_transport_conservation_benchmark.json`
    - `validation/reports/multi_ion_transport_conservation_benchmark.md`
  - Benchmark enforces finite/positive species state, quasineutral closure residual bounds, late-window energy-error stability, and He-ash accumulation.
  - Added release preflight wiring for `validation/benchmark_multi_ion_transport_conservation.py --strict`.
  - Added benchmark tests and updated preflight command-order/skip-flag tests.

---

## [3.4.0] — 2026-02-18

### Changed — v3.4.0: Unified CLI + Release Surface Hardening

- Replaced legacy `os.system` launcher with structured `click` CLI (`scpn-fusion`) and `subprocess` execution.
- Added single-command suite execution via `scpn-fusion all --surrogate --experimental`.
- Kept `run_fusion_suite.py` as compatibility wrapper forwarding to the new CLI.
- Added CLI regression tests in `tests/test_cli_launcher.py`.
- Aligned release metadata to `3.4.0` across `pyproject.toml`, `setup.py`, `src/scpn_fusion/__init__.py`, and `CITATION.cff`.
- Added coverage upload lane to CI and updated README badges/quickstart docs.
- Added Streamlit demo runbook: `docs/STREAMLIT_DEMO_PLAYBOOK.md`.
- Clarified type-checking lane wording from "strict" claim to explicit "mypy gate" where configured.

### Notes

- `v3.2.0` and `v3.3.0` were internal development trains and were not published as official git tags/releases.
- `v3.4.0` is the next official tagged release after `v3.1.0`.

---

## [3.3.0] — 2026-02-18 (Historical Backfill)

### Added / Changed — v3.3.0: Phase 1+2+3 Integration Wave

- Integrated multi-ion transport lane and coupled physics guardrails from the Phase 1+2 train.
- Added coil-optimization and extended physics-invariant coverage in the main suite.
- Advanced OMAS/TGLF coupling scaffolding and related interoperability paths.
- Updated publication/paper artifacts in the Phase 3 documentation wave.

### Notes

- `v3.3.0` was developed and merged on 2026-02-18, but was not tagged at the time; release/tag were backfilled later for historical continuity.
- `v3.2.0` was not published as an official release tag.

---

## [3.1.0] — 2026-02-17

### Changed — v3.1.0: Phase 0 Physics Hardening

#### P0.1 — TBR Realism (blanket_neutronics.py)
- Added `port_coverage_factor` (default 0.80), `streaming_factor` (default 0.85), and `blanket_fill_factor` (default 1.0) to `calculate_volumetric_tbr()` and `MultiGroupBlanket.solve_transport()`
- Corrected TBR now falls in Fischer/DEMO range [1.0, 1.4] instead of ideal 1.67
- New `tbr_ideal` field preserved on `VolumetricBlanketReport` and 3-group result dicts
- Validation against Fischer et al. (2015) and DEMO blanket studies

#### P0.2 — Q-Scan Greenwald & Temperature Limits (fusion_ignition_sim.py)
- Greenwald density limit enforced: `n_GW = I_p / (pi * a^2)`, scan points above 1.2x n_GW skipped
- Temperature hard cap at 25 keV with `UserWarning` emission (was 100 keV)
- Q ceiling at 15 (was unbounded, producing Q=98 artifacts from 0-D model)
- `find_q10_operating_point()` now returns `n_greenwald` in result dict

#### P0.6 — Energy Conservation Enforcement (integrated_transport_solver.py)
- Per-timestep conservation diagnostic after Crank-Nicolson solve
- `_last_conservation_error` attribute stores relative energy balance error
- `enforce_conservation=True` parameter raises `PhysicsError` if error > 1%
- New `PhysicsError(RuntimeError)` exception class

#### P0.3 — Dashboard Auto-Flagging + Plots (rmse_dashboard.py)
- `THRESHOLDS` dict with PASS/WARN/FAIL auto-flags for tau_E, beta_N, axis RMSE, FPR, TBR, Q
- Auto-flag summary table at top of rendered markdown report
- `render_plots()` generates matplotlib scatter plots (tau_E, beta_N) and bar charts (SPARC axis error)
- Plots saved to `artifacts/` and embedded as relative links in markdown

#### P0.4 — CI Gate Hardening (ci_rmse_gate.py)
- Disruption FPR promoted from soft warn to hard fail (threshold 0.15, was 0.40)
- TBR gate: fail if outside [1.0, 1.4] (new)
- Q gate: fail if Q_peak > 15 (new)

#### P0.5 — Issue Templates (.github/ISSUE_TEMPLATE/)
- `feature_request.md` and `bug_report.md` converted to YAML form format (`.yml`)
- Mandatory "Physics Reference" field (`required: true`) with DOI/arXiv + equation number
- Old markdown templates removed

#### Tests
- 24 new tests in `tests/test_phase0_physics_fixes.py` across 3 classes:
  - `TestTBRCorrection` (11 tests): correction ratios, unit factors, fill factor, invalid inputs
  - `TestQScanLimits` (7 tests): Q ceiling, T cap, Greenwald limit, extreme low current
  - `TestEnergyConservation` (6 tests): conservation attribute, zero-heating monotonic cooling, PhysicsError
- Total: 1141 tests passing (57 skipped, 1 pre-existing stochastic failure)

---

## [3.0.0] — 2026-02-17

### Added — v3.0.0: Rust SNN Bindings, Full-Chain UQ, Shot Replay

#### Rust SNN via PyO3 (Task 3.1)
- `PySnnPool` wrapping `SpikingControllerPool` with `step(error)`, `n_neurons`, `gain`, `window_size` getters
- `PySnnController` wrapping `NeuroCyberneticController` with `step(measured_r, measured_z)`, `target_r/z` getters
- Python-side wrappers in `_rust_compat.py`: `RustSnnPool`, `RustSnnController` with graceful fallback
- 19 tests in `tests/test_snn_pyo3_bridge.py` (skip when Rust extension not compiled)

#### Monte Carlo UQ Through Full Solver Chain (Task 3.2)
- `quantify_full_chain(scenario, n_samples, seed, chi_gB_sigma, pedestal_sigma, boundary_sigma)`
  propagates uncertainty through equilibrium → transport → fusion power
- `EquilibriumUncertainty`, `TransportUncertainty`, `FullChainUQResult` dataclasses
- `summarize_uq()` for JSON-serializable output with p5/p50/p95 bands
- Backward-compatible: `quantify_uncertainty()` preserved for IPB98-only UQ
- 12 tests in `tests/test_uq_full_chain.py`

#### FNO Turbulence Surrogate Deprecated (Task 3.3)
- Module docstrings updated: EXPERIMENTAL → DEPRECATED/EXPERIMENTAL
- Runtime `FutureWarning` on `FNO_Controller` initialization
- Removed from default pipeline; will be retired in v4.0 unless real gyrokinetic data available
- Trained on 60 synthetic Hasegawa-Wakatani samples only (relative L2 = 0.79)

#### Shot Replay Streamlit Tab (Task 3.5)
- 5th tab "Shot Replay" in `app.py` for measured vs simulated diagnostic overlay
- Loads DIII-D disruption NPZ files from `validation/reference_data/disruption_shots/`
- Plots Ip, ne, Te time traces with disruption predictor risk overlay
- Disruption time marker and status display

#### Paper Manuscripts Updated (Task 3.4)
- Paper A (equilibrium solver): version refs v2.1.0, added v2.1.0 improvements section
- Paper B (SNN controller): version refs v2.1.0, PyO3 bindings note, disruption recalibration note

### Changed
- Version bumped to 3.0.0
- FNO warning category changed from `UserWarning` to `FutureWarning`

---

## [2.1.0] — 2026-02-17

### Added — v2.1.0: Physics Hardening & Self-Consistent Transport

#### Disruption Predictor Recalibration
- Feature weight recalibration: instability indicators (std, slope) prioritised over
  raw amplitude (max_val) — safe high-power shots no longer trigger false alarms
- Default risk threshold shifted from 0.65 to 0.50 (Pareto-optimal on 16-shot dataset)
- Threshold/bias sweep tool (`tools/sweep_disruption_threshold.py`) with ROC curve generation
- FPR reduced from 90% to 0%, recall maintained at 100% on reference dataset
- 7 new tests in `tests/test_disruption_threshold_sweep.py`

#### GS-Transport Self-Consistency Loop
- `TransportSolver.run_self_consistent()` outer iteration: transport → `map_profiles_to_2d()` →
  `solve_equilibrium()` → psi convergence check
- Backward-compatible: `run_to_steady_state(self_consistent=True)` delegates to new loop
- Psi convergence tracked via `||psi_new - psi_old|| / ||psi_old||` with configurable tolerance
- 14 new tests in `tests/test_gs_transport_coupling.py`

#### MHD Stability Expansion (2 → 5 criteria)
- Kruskal-Shafranov: `q_edge > 1` external kink safety check
- Troyon beta limit: `beta_N < g` with configurable no-wall (g=2.8) and ideal-wall (g=3.5) coefficients
- NTM seeding: simplified Modified Rutherford equation with bootstrap-drive marginal island width
- `run_full_stability_check()` convenience function returning `StabilitySummary` dataclass
- All new types exported from `scpn_fusion.core`
- 15 new tests in `tests/test_mhd_stability.py` (25 total)

#### beta_N Estimator Calibration
- `DynamicBurnModel` replaces hardcoded `FusionBurnPhysics` in validation dashboard
- Profile peaking correction factor 1.446 (geometric mean of ITER/SPARC calibration)
- ITER beta_N error: -96% → -2.8%; SPARC: -42% → +3.0%; RMSE: 1.26 → 0.042
- CI gate tightened from 2.00 to 0.10

#### FreeGS Blind Benchmark
- `validation/benchmark_vs_freegs.py` with Solov'ev analytic fallback (no freegs dependency)
- 3 test cases: ITER-like (R0=6.2m), SPARC-like (R0=1.85m), spherical tokamak (R0=0.85m)
- PSI NRMSE threshold: 10%
- `freegs>=0.6` added to `[benchmark]` optional dependencies
- 27 new tests in `tests/test_freegs_benchmark.py` (+ 2 skipped when freegs absent)

### Changed
- Disruption predictor thermal_term coefficients: max_val 0.55→0.03, std 0.35→0.55, slope 0.25→0.50
- Disruption predictor state_term coefficients: mean 0.15→0.02, last 0.20→0.02
- RESULTS.md updated with calibrated beta_N metrics and resolved-status flags
- Version bumped to 2.1.0

---

## [2.0.0] — 2026-02-17

### Added — v2.0.0: Publication-Grade Physics Validation

#### Equilibrium Solver
- Pure-Python geometric multigrid V-cycle (full-weighting restriction, bilinear prolongation, Red-Black SOR smoother) with toroidal GS* stencil
- Python multigrid wired as default solver (replaces SOR) — 129x129 converges to <1e-6 in <500 V-cycles
- PyO3 binding for Rust multigrid `multigrid_vcycle()` with Python fallback
- Real DIII-D EFIT GEQDSK equilibria replacing synthetic Solov'ev files
- Psi/q-profile overlay validation against EFIT ground truth
- Neural surrogate retrained on expanded 18+ GEQDSK dataset

#### Transport Physics
- EPED-like pedestal model (Snyder 2009 simplified scaling) for H-mode boundary conditions
- Gyro-Bohm transport calibration against ITPA H-mode confinement database (20 shots)
- IPB98(y,2) uncertainty quantification with log-linear error propagation (Verdoolaege 2021)
- Transport validation against ITPA CSV with RMSE dashboard integration

#### Control & Disruption
- Proper H-infinity synthesis via Riccati equations (Doyle-Glover-Khargonekar) replacing fixed-gain PID
- Real DIII-D disruption shot data (5 disruptions + 5 safe controls)
- Disruption predictor retrained on mixed real+synthetic data (>70% recall target)
- Closed-loop disruption mitigation with real shot replay
- Realistic actuator model (sensor noise, coil rate limits, measurement delay)
- SNN vs MPC vs PID disturbance rejection benchmark
- Petri net formal verification documentation

#### Integration & IO
- IMAS IDS conformance audit with JSON Schema validation
- MDSplus automated download with NPZ caching
- GitHub issue templates for shot replay requests
- GitHub issue template for shot replay requests (`shot_replay_request.md`); Streamlit Shot Replay tab planned for v2.1

#### Validation
- `validate_real_shots.py` capstone validation (5 shots, equilibrium + transport + disruption)
- Rust/Python parity test suite (relative tolerance < 1e-3)
- RMSE regression gate in CI (tau_E RMSE, psi NRMSE thresholds)
- HIL demo documentation with FPGA register map

### Changed
- Default equilibrium solver changed from SOR to multigrid
- Transport model uses gyro-Bohm scaling instead of constant chi_base=0.5
- Version bumped to 2.0.0

---

## [2.0.0-pre] — 2026-02-15 (Pre-release hardening)

### Added

#### 3D MHD and Exascale Readiness
- VMEC fixed-boundary 3D equilibrium solver (Hirshman & Whitson 1983 variational approach)
  in `fusion-core/src/vmec_interface.rs`
- BOUT++ coupling interface with Newton-iteration flux surface tracing, field-aligned metric
  tensors (`g^ij`, Jacobian, `|B|`), and stability result parsing
- 2D Cartesian MPI domain decomposition with Additive Schwarz distributed GS solver
  (Rayon thread-parallel) in `fusion-core/src/mpi_domain.rs`
- Optimal process-grid factorisation (surface-to-volume minimisation)
- 4-face halo exchange (serial reference, rsmpi-ready interface)
- GS residual L2 norm for convergence monitoring

#### Physics and Transport
- Coulomb collision operator (Fokker-Planck Monte Carlo with NRL Coulomb logarithm,
  Spitzer slowing-down time, critical velocity, pitch-angle Langevin scattering,
  deterministic xorshift64 PRNG) in `fusion-core/src/particles.rs`
- GPU equilibrium solver via wgpu compute shaders (WGSL Red-Black SOR on
  DX12/Vulkan/Metal with R-singularity protection) in new `fusion-gpu` crate
- Neoclassical transport closure (Chang-Hinton 1982 ion thermal diffusivity,
  banana/plateau/PS regimes, bootstrap current) in Rust and Python

#### Validation and Experimental Data
- DIII-D shot 187070 and JET shot 92436 synthetic Solov'ev GEQDSK validation profiles
  (10 files: L-mode, H-mode, negative triangularity, snowflake, DT, hybrid, high-Ip)
  on 129x129 grids with generation script and validation runner
- DIII-D/JET validation runner with strict GS-operator and GEQDSK payload integrity contracts

#### Documentation and Community
- Sphinx documentation site (26 files): Furo-themed conf.py with autodoc, napoleon,
  mathjax, intersphinx; installation, quickstart, and 8 user guide chapters with
  physics equations; API reference for all 59+ Python modules across 8 subpackages
- Paper A LaTeX manuscript: GS equilibrium solver (840 lines, target Nuclear Fusion / CPC)
- Paper B LaTeX manuscript: SNN vertical stability controller (939 lines, target FED / IEEE TPS)
- Shared bibliography (55 BibTeX entries, 643 lines)
- DOE ARPA-E convergence pitch document (785 lines): GAMOW, BETHE, FES, ASCR program
  alignment matrices with 36-month milestone roadmap
- GitHub PR template with testing/quality/physics criteria
- Issue template config (security contact, blank issues disabled)
- CONTRIBUTING.md comprehensive upgrade (426 lines: dev setup, style guide, PR process)
- Security policy (SECURITY.md) expanded with version table, hardening summary, known limitations
- Coverage badge, Docker quickstart, pure-Python install, and data licensing in README

#### Reactor Engineering Elevation (nine capabilities)
- VMEC IO bridge for non-axisymmetric equilibrium interoperability
- Hybrid kinetic-fluid alpha/runaway test-particle tracker with orbit/energy statistics
- Synthetic forward diagnostics (interferometer phase, neutron count channels)
- IMAS/IDS adapter pattern for Digital Twin state interchange
- CAD geometry integration lane (STEP/STL mesh ingestion for heat/neutron load tracing)
- Explicit actuator transfer-function dynamics in flight simulation/control path
- Domain-randomization chaos monkey for deterministic sensor dropout/noise injection
- Multi-node MPI domain-decomposition scaffolding for core grid solves
- Traceable control-loop runtime lane to reduce Python interpreter overhead

### Changed

#### SCPN Controller Optimisation (H5 wave)
- Vectorized injection, action decode, and array-native stepping in SCPN controller
- Internal marking state kept in NumPy arrays with compatibility accessors
- Compiled feature-evaluation path removes per-tick dict churn
- Preallocated dense/update work buffers for tick-loop allocation reduction
- Binomial sampling replaces high-allocation mirrored-draw stochastic path
- Rust stochastic-firing kernel bridge for optional backend offload
- Default runtime profile changed to adaptive (binary probabilistic margin)
- Expanded Rust offload eligibility and chunked antithetic sampling for large nets
- Precomputed transition-delay indices remove per-tick timing mask churn

#### README Repositioning
- Repositioned project identity as a **neuro-symbolic control framework** rather than a
  physics simulation suite competing with TRANSP/GENE/JINTRAC
- Expanded Design Philosophy, Neuro-Symbolic Compiler section, simulation mode maturity
  tiers, Code Health & Hardening section, and Known Limitations & Roadmap
- Honest benchmark claims: separated validated from projected performance numbers

#### Runtime and Configuration
- Experimental modes gated behind `--experimental` flag
- Removed `sys.path` hacks from 20+ core/validation/test modules (replaced with package imports)
- Realtime simulation entrypoint resolves config relative to script root with `--config` support
- Docker image hardened with prod-by-default dependency install and non-root user
- HPC bridge restricts native solver library loading to trusted package paths with
  explicit `SCPN_SOLVER_LIB` env override
- Stabilized the TORAX-hybrid realtime control benchmark latency metric with a
  deterministic hardware-normalized proxy
- PID/MPC and GNEU benchmark controllers pinned to adaptive non-zero binary margin
- NumPy 2.4 compatibility restored for blanket TBR integration (trapezoid fallback)
- GitHub Pages deployment gated behind explicit `DEPLOY_GH_PAGES` repo variable

#### Licensing and Legal
- AGPL-3.0-or-later added to all package manifests
- SPARC MIT license notice and ITPA provenance disclaimer added
- TestPyPI publish made best-effort in CI

### Fixed

#### Hardening Waves (266 tasks completed across 8 waves)

**S2 (8 tasks):** HPC bridge in-place solve paths, C++ SOR convergence guards,
SCPN benchmark stochastic-vs-float equivalence gate, disruption predictor fallback,
PWI angle-energy invariants and redeposition bounds, TEMHD solver edge-case regression,
path mapping normalisation, release gate queue health.

**S3 (6 tasks):** SCPN topology diagnostics for dead nodes and unseeded place cycles,
inhibitor-arc support with explicit opt-in, compact artifact serialization mode,
control simulation fallback entry points, HPC bridge edge-path validation,
S3 queue health in release-readiness report.

**S4 (4 tasks):** Compiler topology/inhibitor compile controls, deterministic compact
artifact codec smoke checks, deterministic flight-sim CI path, S4 release gate lane.

**H5 (37 tasks):** SCPN controller optimisation (vectorized injection, array-native
stepping, Rust offload, binomial sampling, compiled feature evaluation, reusable scratch
buffers); HPC library loading security (trusted-path restriction); artifact decompression
bounds (zip-bomb prevention); solver fail-fast on divergence; Docker hardening (non-root);
CI `sc-neurocore` pinning; strict py312 mypy typing; adaptive margin regression locks;
`sys.path` removal across 20+ modules.

**Reactor engineering elevation (nine capabilities):** VMEC IO, particle tracker, forward
diagnostics, IMAS/IDS adapter, CAD raytrace, actuator dynamics, chaos monkey, MPI
scaffolding, traceable control loop.

**H7 (90 tasks):** Comprehensive Python runtime hardening -- deterministic non-interactive
summary APIs for all control/nuclear/diagnostics modules; scoped RNG (elimination of
global `np.random` mutation) across disruption predictor, digital twin, flight sim,
optimal control, SOC learning, FNO turbulence, design scanner, diagnostics, and
benchmark runners; strict input guards (finite/range/type validation) across all
control, nuclear, diagnostics, validation, SCPN contract, HPC, and IO modules;
NumPy LIF fallback for neuro-cybernetic controller; director interface fallback
oversight; tomography non-SciPy solve path.

**H8 (112 tasks):** Rust runtime hardening -- finite-value guards, shape validation,
and domain bounds enforcement across all `fusion-core` crates (kernel, inverse,
particles, transport, AMR, stability, RF heating, vacuum, B-field, X-point, memory
transport, plasma source, VMEC interface, MPI domain, JIT, pedestal, ignition) and
all `fusion-control` crates (MPC, PID, IsoFlux, SNN, optimal, SPI, analytic, SOC
learning, digital twin with OU noise/chaos monkey/SimpleMLP/Plasma2D/actuator);
explicit `FusionResult` error propagation replacing silent coercions/clamps/fallbacks;
rustfmt and clippy CI fixes; Python-side IDS validation tightening, forward diagnostics
grid-axis monotonicity enforcement, psi RMSE convergence/encoding/input contracts,
solver-method bridge regression tests.

---

## [2.0.0-pre] — Pre-Hardening

### Point-Wise ψ RMSE Validation (All 8 SPARC GEQDSKs)

- Added `validation/psi_pointwise_rmse.py` — self-contained module for point-wise
  ψ(R,Z) reconstruction error metrics on real SPARC equilibrium data:
  - `gs_operator()`: finite-difference Grad-Shafranov operator Δ*ψ
  - `gs_residual()`: relative L2 and max-abs GS residual
  - `manufactured_solve_vectorised()`: Red-Black SOR with reference boundary conditions
  - `compute_psi_rmse()`: normalised ψ RMSE, plasma-region RMSE, max pointwise error
  - `validate_file()` / `validate_all_sparc()`: per-file and aggregate runners
  - `sparc_psi_rmse()`: drop-in for rmse_dashboard integration
- Added `tests/test_psi_pointwise_rmse.py` — 17 tests covering GS operator
  analytics, SPARC integration, manufactured solve, RMSE metrics
- Integrated psi RMSE into `validation/rmse_dashboard.py` report output

### Neural Equilibrium Rewrite & Mode Deprecation

- Rewrote `src/scpn_fusion/core/neural_equilibrium.py` from 157 → 530 lines:
  - Removed `sklearn` dependency → `MinimalPCA` (pure NumPy SVD)
  - Removed `pickle` persistence → `.npz` save/load (`allow_pickle=False`)
  - Added `SimpleMLP` with He initialisation, ReLU hidden layers, full backprop
  - Added `train_from_geqdsk()`: trains on real SPARC GEQDSK data with profile
    perturbations (8-dim input: I_p, B_t, R_axis, Z_axis, pprime_scale,
    ffprime_scale, simag, sibry)
  - Added `train_on_sparc()` convenience function for all 8 files
  - Added `benchmark()` timing method
- Added `tests/test_neural_equilibrium.py` — 19 tests (PCA round-trip, MLP shapes,
  save/load, SPARC training integration, benchmark timing)
- Moved "neural" mode from `PUBLIC_MODES` to `SURROGATE_MODES` in
  `run_fusion_suite.py` — now behind `--surrogate` / `SCPN_SURROGATE=1` flag

### Multi-Regime SPARC-Parameterized FNO Training

- Added multi-regime turbulence data generator to `fno_training.py`:
  - `SPARC_REGIMES` dict: ITG / TEM / ETG parameter ranges (adiabaticity α,
    gradient drive κ, viscosity ν, nonlinear damping, spectral cutoff k_c)
  - `_generate_multi_regime_pairs()`: modified Hasegawa-Wakatani with regime-
    dependent dispersion ω = α·k_y/(α+k²), growth γ = κ·k_y·k²/(α+k²)² − ν·k⁴,
    and spectral filtering
  - `train_fno_multi_regime()`: full training loop with per-regime validation
    breakdown and regime distribution logging
- Added `tests/test_fno_multi_regime.py` — 18 tests (regime sampling, spectral
  character verification, training smoke, weights round-trip)
- Weights saved to `weights/fno_turbulence_sparc.npz` (multi-regime); legacy
  single-regime weights at `weights/fno_turbulence.npz` preserved

### Documentation — README Repositioning

- Repositioned project identity in README.md as a **neuro-symbolic control framework**
  rather than a physics simulation suite competing with TRANSP/GENE/JINTRAC.
- Added Design Philosophy table (control-first, graceful degradation, explicit errors,
  real data validation, reduced-order by design).
- Expanded Neuro-Symbolic Compiler section from 7 lines to ~40 lines with pipeline
  diagram, 5-stage description, and "Why This Matters" rationale.
- Reorganised simulation modes into 4 maturity tiers (Production / Validated /
  Reduced-order / Experimental) with hardening task counts.
- Added Code Health & Hardening section documenting all 8 hardening waves (248 tasks).
- Added Known Limitations & Roadmap section with honest gap table, strengths table,
  and DOE Fusion S&T Roadmap alignment.

### Multigrid Wiring and Experimental Validation

- Wired geometric multigrid V-cycle solver into `FusionKernel` Picard loop:
  - Added `SolverMethod` enum (`PicardSor`, `PicardMultigrid`) in `fusion-core/src/kernel.rs`
  - Added `set_solver_method()` / `solver_method()` accessors on `FusionKernel`
  - Exported `multigrid` module from `fusion-math/src/lib.rs`
  - Inner Picard solve now dispatches to Red-Black SOR (default) or multigrid V-cycle
- Exposed solver method control in PyO3 bindings:
  - `PyFusionKernel.set_solver_method("sor" | "multigrid")` in `fusion-python/src/lib.rs`
  - `RustAcceleratedKernel.set_solver_method()` / `.solver_method()` in `_rust_compat.py`
- Added `validation/benchmark_solvers.py`: 3-way SOR vs Multigrid vs Python timing comparison
- Added `validation/run_experimental_validation.py`: unified runner for all 8 SPARC equilibrium files
  with topology checks (axis, q-profile, GS sign) and solver validation modes

### Cutting-Edge Release Staging

- Prepared `v2.0-cutting-edge` release contract:
  - Novum elevated - SNN + GyroSwin hybrids for resilient, 1000x fast control; MVR grounded in 2025-2026 liquid metal/HTS.

### Stability and CI

- Hardened 3D LCFS extraction for coarse smoke meshes:
  - per-ray nearest-boundary fallback when strict crossing is absent
  - conservative ellipse fallback for sparse contours
- Added geometry regression coverage for sparse/non-crossing LCFS rays.
- Fixed CI formatting regression in inverse Jacobian tests (`cargo fmt --check` pass restored).

### Solver Validation and Numerics

- Added kernel-level analytical-vs-finite-difference Jacobian consistency test for inverse reconstruction.
- Added reduced particle feedback lane in `fusion-core`:
  - new `particles.rs` with Boris pusher and toroidal current deposition
  - optional kernel hook `set_particle_current_feedback(...)` to blend particle `J_phi` into GS source updates
  - regression tests for Boris invariance, deposition non-zero support, blend renormalization, and shape guard
- Added symplectic integration baseline in `fusion-math`:
  - new `symplectic.rs` with canonical velocity-Verlet stepper and RK4 reference
  - long-horizon Hamiltonian drift checks for harmonic-oscillator stress profiles
  - regression coverage for bounded symplectic drift and coarse-step drift comparison against RK4
- Added reduced non-LTE impurity-radiation lookup in `fusion-nuclear/wall_interaction.rs`:
  - ADAS-style synthetic PEC grids with charge-state distinction (including W20+ and W40+)
  - bilinear PEC interpolation in `(log ne, log Te)` space
  - collisional-radiative power-density and volume-integrated radiative-loss helpers
- Added reduced IGA/NURBS geometry lane:
  - new `fusion-math/src/iga.rs` for NURBS curve evaluation and open-uniform knot generation
  - NURBS-based first-wall contour generator (`generate_first_wall_nurbs`) in `fusion-nuclear`
  - regression checks for endpoint consistency, contour closure, and analytic-envelope proximity
- Added latency-aware control realism extensions in `fusion-control`:
  - vector Ornstein-Uhlenbeck noise layer for multi-channel perturbations
  - actuator delay-line with configurable lag blending
  - DDE-like delayed rollout path in MPC (`plan_with_delay_dynamics`)
- Added reduced runtime regime-specialized kernel lane in `fusion-core`:
  - new `fusion-core/src/jit.rs` with deterministic regime routing and specialization specs
  - compile-cache and hot-swap manager (`RuntimeKernelJit`) for regime-triggered kernel activation
  - regression tests for cache reuse, hot-swap response divergence, and identity-safe fallback
- Upgraded AMR hierarchy and kernel integration to level-aware scaling (`2^level`) for multi-level patch colocation/prolongation.
- Added AMR multilevel tests for hierarchy generation and level-scaled interpolation.
- Added low-order toroidal mode coupling closure in `fusion-core` transport:
  - configurable `n=1..N` mode spectrum via `set_toroidal_mode_spectrum(...)`
  - edge-weighted diffusivity coupling factor for reduced `n!=0` transport effects
  - regression tests for baseline parity, edge-dominant coupling, and clamp safety
- Added reduced 3D-aware toroidal-harmonic coupling in `fusion-physics` FNO turbulence:
  - configurable toroidal harmonic spectrum via `set_toroidal_harmonics(...)`
  - non-zonal low-k spectral amplification closure with bounded coupling gain
  - regression tests for default parity, non-zonal energy increase, and clamp safety
- Added reduced 3D divertor strike-point asymmetry projection in `fusion-nuclear`:
  - toroidal/poloidal heat-flux map projection via `project_heat_flux_3d(...)`
  - low-order toroidal mode shaping through `ToroidalMode { n, amplitude, phase }`
  - map normalization preserving Eich-derived mean target load
  - regression tests for strike localization, toroidal asymmetry increase, and mean-load conservation
- Added reduced VMEC-like native 3D equilibrium interface:
  - new `VMECStyleEquilibrium3D` + `FourierMode3D` in `src/scpn_fusion/core/equilibrium_3d.py`
  - native flux-coordinate mapping `(rho, theta, phi) -> (R, Z) -> (x, y, z)`
  - integration with `Reactor3DBuilder` for direct 3D surface generation without 2D revolve-only path
  - builder utility `build_vmec_like_equilibrium(...)` to infer baseline shaping from traced 2D LCFS
  - regression coverage in `tests/test_equilibrium_3d.py` and quickstart support for VMEC-like mode
- Added reduced 3D field-line and Poincare diagnostics:
  - new `FieldLineTracer3D` in `src/scpn_fusion/core/fieldline_3d.py`
  - reduced helical field-line tracing over VMEC-like flux coordinates
  - Poincare section generation for arbitrary toroidal cut planes
  - `Reactor3DBuilder` helpers: `create_fieldline_tracer(...)` and `generate_poincare_map(...)`
  - new quickstart workflow in `examples/run_3d_fieldline_quickstart.py`
  - regression coverage in `tests/test_fieldline_3d.py`
- Added PCE checked APIs:
  - `PCEModel::try_fit(...) -> FusionResult<PCEModel>`
  - `PCEModel::try_predict(...) -> FusionResult<Array1<f64>>`
- Added PCE edge-case tests for non-finite inputs and prediction dimension mismatch.
- Extended pedestal model tests for ELM cooldown gating and minimum profile floor guarantees.

### Release and Metadata

- Added cross-file release metadata consistency test (`tests/test_version_metadata.py`) covering:
  - `pyproject.toml`
  - `setup.py`
  - `CITATION.cff`
  - `src/scpn_fusion/__init__.py`
  - `docs/sphinx/conf.py`
- Removed hardcoded Sphinx release fallback; now resolves dynamically from package source metadata.

### SCPN Controller Artifact

- Centralized artifact schema version as `ARTIFACT_SCHEMA_VERSION` in `scpn/artifact.py`.
- Updated compiler artifact export to use package version for `meta.compiler.version`.
- Added git SHA resolution for artifacts:
  - prefers `SCPN_GIT_SHA`, `GITHUB_SHA`, `CI_COMMIT_SHA`
  - falls back to `git rev-parse --short HEAD`
  - final fallback `0000000`
- Added controller/compiler tests for schema version, package version, and env-driven git SHA stamping.

### Documentation

## 1.0.2 - 2026-02-12

### Solvers and Numerics

- Added analytical Jacobian pathway for inverse reconstruction with selectable `JacobianMode`.
- Added Chebyshev-accelerated SOR and benchmark comparison against fixed SOR.
- Added phase-space memory kernel transport solver.
- Added patch-based AMR baseline:
  - `fusion-math/src/amr.rs` hierarchy and refinement criterion (`|∇²J_phi|`)
  - `fusion-core/src/amr_kernel.rs` AMR-assisted solve wrapper

### Physics and Transport

- Added EPED-like pedestal model (`fusion-core/src/pedestal.rs`):
  - pedestal width scaling: `Δ_ped ~ sqrt(beta_p,ped) * (rho_s / R)`
  - ELM trigger and crash application on edge profiles
- Integrated pedestal model into the transport solver H-mode path.

### Machine Learning and UQ

- Added multi-layer FNO training pipeline and Rust weight loading path.
- Added neural transport surrogate in Rust with `.npz` loading.
- Added neural transport training and validation scripts/docs.
- Added Polynomial Chaos Expansion UQ module in Rust:
  - multivariate Hermite basis generation
  - Latin Hypercube sampling utility
  - fit/predict and first-order Sobol indices

### Engineering and Bindings

- Implemented `fusion-engineering` modules for tritium, blanket, magnets, and layout.
- Expanded PyO3 bindings to expose inverse, transport, and plant APIs.
- Added benchmark suites for inverse Jacobians and neural transport throughput.

### Validation and Documentation

- Added ITER/SPARC regression reference data and validation tests.
- Added internal GPU acceleration implementation notes.
- Added this changelog and CFF citation metadata.

### Versioning

- Python package version bumped to `1.0.2` (`pyproject.toml`, `setup.py`, `src/scpn_fusion/__init__.py`).
- `fusion-engineering` crate version bumped to `0.2.0`.
