# Changelog

All notable changes to QEnvS are listed here. Task ids carry their own version
suffix (`-vN`); a released task is never changed in place.

## [Unreleased]

### Added

- `rewind/Practice-v0` and `qenvs.envs.UnitaryRewind`: undo an unknown qubit rotation after
  using it 3 times, with two memory qubits owned by the agent and one sampled pass or fail bit
  as the reward. Actions are 63 rotation angles or 8 x 8 unitaries. Ships with 8 validation
  checks. Design in `docs/design/unitary-rewind.md`.
- `examples/rewind_parameter_shift.py`: a learner that uses only the pass or fail bits. It
  scores above the certified line in 17 of 20 runs with 3.9 million episodes each.
- `qenvs.certificates`: a stored proof that no controller without joint processing of
  different received qubits scores above 0.830971 on this task, checked with NumPy only.
- `Environment.pulse_controls`: false for tasks whose actions are gate angles. Pulse export,
  amplitude errors, finite resolution and observation modes reject such tasks.
- `qubit/LandauZener-v0` and `qenvs.models.LandauZener`: a fixed avoided crossing with the
  energy bias as the control (optional `sigma_y/2` control for counterdiabatic driving, pure
  dephasing), with a time-optimal reference pulse, 15 validation checks (asymptotic and exact
  finite Landau-Zener probability, static bias, bounded minimum time, counterdiabatic driving,
  dephasing, constraints, solver convergence, QuTiP) and a model page. The episode length is
  part of the physics: at `T = pi / delta` an idle control already solves the task, so the
  default is `T = 5`.
- `qenvs.wrappers.FiniteResolution` and `qenvs.wrappers.quantize`: round the control amplitudes to
  the levels of a converter with 2 to 16 bits (zero and both bounds are levels), with a
  straight-through or zero gradient. Opt-in; no task changes. Design in
  `docs/design/finite-resolution-control.md`.
- `qenvs.verify.verify_pulse` and `qenvs verify-pulse`: replay a stored pulse and report per
  check the measured error, the tolerance and a status (`record`, `recorded_value`, `bounds`,
  `solver` with SciPy matrix exponentials and no dynamiqs code, `grid`, `converter`). The
  overall status is never `pass` when an applicable check did not run, could not be judged or
  is not implemented yet (`stage_status` gives the verdict of the implemented checks).
  Tolerances are measured per model, precision and open or closed dynamics
  (`scripts/verify_tolerances.py`); unmeasured models and tolerances above the accuracy limit
  are not passed. First of three stages of `docs/design/pulse-verification.md`.
- `verify_pulse`, second stage: `truncation` (transmon gate tasks at one and two more levels,
  judged against the accuracy limit, with the peak leakage and top-level population inside
  the pulse), `quantum_channel` (gate tasks, each Pauli eigenstate or two-qubit stabiliser
  state evolved on its own against the env's map) and `independent_model` (QuTiP replay of a
  model written from the model page, for the qubit, Landau-Zener and transmon tasks; `skip`
  without QuTiP). A transmon X or SX pulse can now verify as `pass` (exit code 0). The CR
  reference pulse fails `truncation` at the default 3 levels (fidelity change `3.6e-4` at 4
  levels).
- `Pulse.from_actions` records the JAX `precision` (`'float64'` or `'float32'`) in the
  metadata, which `verify_pulse` uses to choose the tolerance of a recorded objective.

### Changed

- `scipy>=1.14` is a direct dependency (used by `qenvs.verify`); JAX already requires it, so
  installations do not change. The float32 CI job also runs `tests/test_verify.py`.

- CI: a ci or docs run that a GitHub outage fails without any failed step (jobs never
  created, a lost runner) is rerun automatically, at most twice in total (`retry.yml`); a run
  with a failed test, lint or build step is never retried.

### Fixed

- `tests/test_examples.py` compares JAX arrays with `numpy.testing.assert_allclose`: pytest 9.2
  `approx` reads `expected.flat`, which JAX arrays refuse, so the weekly newest-dependency
  job failed.
- The release build takes its version from the pushed tag. The first 0.3.2 build came out as
  0.3.2rc1 because the rc1 tag was on the same commit; it was rebuilt from the `v0.3.2` tag
  and the GitHub release files were replaced with the 0.3.2 files from PyPI (same
  attestations). The `v0.3.2rc1` tag was removed for the rebuild; 0.3.2rc1 on PyPI was built
  from 23ecc6e, the commit of `v0.3.2`.

## [0.3.2] - 2026-10-22

Final release of the 0.3.2a1 features (battery subsystems for custom models, endpoint
trajectory diagnostics, the auditable control example) with the fixes below.

### Changed

- Versioning: a patch release may now carry backward-compatible additions as well as fixes;
  the minor number moves only for changes that can break existing code (docs/stability.md,
  RELEASING.md). Up to 0.3.1 patches carried fixes only.
- Documentation and install instructions describe the subsystem and trajectory features as
  part of 0.3.2 instead of an alpha.
- `rollout_metrics` (new in 0.3.2a1) raises `ValueError` for a bool, string or traced `dt`, a
  `method` that is not a dynamiqs solver and `metrics` that is not a mapping; an integer `dt`
  is converted to float.
- Release and CI: a tag publishes only a commit on main (which takes only pull requests with
  passing checks), the test matrix runs in parallel, a pull request that changes only
  documentation runs only the tests that read documentation, scheduled and manual CI runs no
  longer replace a pending push run, a docs deployment on main is no longer cancelled by the
  next push, and every release and deploy job has a timeout.

### Fixed

- The trajectory docs no longer claim that action precision is always preserved: with
  `jax_enable_x64` off, JAX converts float64 actions to float32 (independent review).
- A wrong-size `subsystem_hamiltonian` now reports the expected size of the retained
  subsystems instead of the drift dimension.
- Validation wording on the docs home page and in `llms.txt` is scoped like the README.
- `HamiltonianModel.from_operators` passes `battery_subsystems` and `subsystem_hamiltonian`
  only when they are given, so a subclass whose `__init__` has the 0.3.0 signature still
  works through the factory (regression in 0.3.2a1).
- An invalid `battery_subsystems` names the `dims` its indices refer to, and the class
  docstring and the missing-battery error mention the subsystem route.

### Tests

- A complex Hermitian subsystem Hamiltonian with a coherent state on nonadjacent factors
  (catches conjugation and transpose errors), tighter float32 tolerances with their
  derivation, and x64 markers on the float64-only trajectory tests.
- Partial trace and embedding with the leading factor traced out (a permutation that is not
  its own inverse), the ground-energy gate on both sides, the factory with a 0.3.0-style
  subclass, unclipped physical amplitudes, `rollout_metrics` argument checks, the auditable
  example's model-by-candidate matrix against direct rollouts, and a smoke run of its
  `main()`. Each kills a mutant that survived review.

## [0.3.2a1] - 2026-10-19

### Changed

- Scope public physics-validation claims to the checks available for each model and record
  the repository-backed round 6 review findings and statistical limitations.
- Add serial float32 validation, weekly newest-dependency tests and pull-request documentation
  builds to CI. Documentation deployment remains restricted to the main branch.

### Added

- Document the maintainer-approved additive API exception for this alpha only.
- Check subsystem rewards and trajectory endpoints, batching and gradients in
  both CI precision modes with explicit float32 tolerances.

- Custom Hamiltonian models can declare battery subsystems and a local Hamiltonian,
  with reduced-state work and a consistent full-space energy operator.
- New endpoint trajectory diagnostics keep the action precision of the active JAX
  configuration (float64 actions need `jax_enable_x64`) and expose
  explicit solver settings without changing environment rollout or robust metrics.
- Add a small auditable control example with all-candidate replay, fixed warmup,
  optimizer traces and source provenance. No released task behavior changes.

## [0.3.0] - 2026-10-16

### Added

- `transmon/CRGate-v0`: two-qubit cross-resonance gate on two coupled multi-level transmons
  (`qenvs.models.two_transmon.TwoTransmon`: Duffing oscillators with exchange coupling, CR
  drive on the control and a cancellation drive on the target, optional T1/T2), target
  ZX(pi/2) on the computational subspace with leakage, and a calibrated flat-top reference
  pulse. `GateControl` and `qenvs.gates` gain a backward-compatible `subspace` argument.
- `battery/DickeLocal-v0`: the Dicke battery with local emission, dephasing and pumping on
  every cell (`qenvs.models.dicke_local.DickeBatteryLocal`, permutation-invariant method of
  Shammah et al. 2018, all spin sectors), checked against a brute-force 2^N simulation to
  1e-8. `battery/Dicke-v0` is unchanged.
- `qenvs.pulses`: an immutable `Pulse` record with units and provenance, lossless JSON and
  NPZ round trips, exact resampling of piecewise-constant pulses to an AWG sample period,
  padding, rad/ns and MHz conversion; `Transmon.from_properties` reads T1, T2, frequency
  and anharmonicity from a plain dict with explicit units or Qiskit-style SI values.
- Realistic RL conditions (design: `docs/superpowers/specs/2026-10-15-realistic-rl-conditions-proposal.md`):
  `qenvs.wrappers.ParameterRandomization` (episode-fixed model parameters drawn from
  `Normal`, `Uniform` or `TruncatedNormal` offsets with support checks at construction, optional
  oracle observation), `qenvs.wrappers.ControlErrors` (gain and offset errors per episode,
  relative noise per step, `info["clip_fraction"]`), `qenvs.wrappers.ObservationModel` and
  `qenvs.make(..., observation=, shots=, diagnostics=, observables=)` (modes `state`,
  `expectations`, `correlations`, `time`; exact finite-shot measurement in the eigenbasis of each
  observable; exact values only in `info["diagnostics"]` when asked for), and
  `qenvs.robust.evaluate` and `stability` (mean, CVaR of the lowest 10 percent, percentile
  bootstrap intervals, episode return reported separately). Every random number comes from a
  fixed key tree (`qenvs.keys`). The model contract gains `parameter_specs`, `parameter_values`,
  `with_parameters`, `check_parameters` and `correlation_observables` (all additive), and
  `HamiltonianModel.from_operators(..., parameters=...)` adds randomisable terms
  `H0 + sum_k p_k O_k`. `qenvs.wrappers` no longer needs gymnasium for these classes.
- Release safety rails: an API gate (`tests/test_api_stability.py`, griffe diff against the
  last release tag), a behaviour snapshot of every released task
  (`tests/golden/tasks.json`), and `RELEASING.md` with a release-candidate process.

### Changed

- `GymnasiumEnv` and `GymnasiumVectorEnv` derive episode keys as
  `fold_in(PRNGKey(seed), i)`; in the vector environment the `j`-th episode of sub-environment
  `b` is episode `i = j * num_envs + b`. Environments with random resets therefore see different
  samples than in 0.2 (sub-environment `b` used to follow `GymnasiumEnv(seed=seed + b)`). The
  built-in tasks reset deterministically and are unchanged (behaviour snapshot).

### Deprecated

- `qenvs.toolkit.UNITS`, removed in 0.2.0 without a deprecation period, is restored and
  emits a `DeprecationWarning`; it will be removed in 0.4. Units are per task: use
  `qenvs.registry[task_id].units`.

## [0.2.0] - 2026-10-15

### Added

- `transmon/XGate-v0` and `transmon/SXGate-v0`: single-qubit gate synthesis on a
  multi-level transmon (`qenvs.models.transmon.Transmon`: anharmonicity, I/Q drive, RWA)
  in hardware units (time in ns, angular frequency in rad/ns, kwargs in GHz and
  microseconds), closed or with T1/T2. Gaussian DRAG pulse helpers with the DRAG
  coefficients confirmed numerically, and a DRAG reference pulse per task.
- `qenvs.envs.gate.GateControl`: gate environment on the accumulated propagator (closed)
  or superoperator (open); reward is the gain of the leakage-aware average gate fidelity.
- `qenvs.gates`: X, Y, Z, H, SX (IBM convention) and Rz targets; average gate fidelity
  (Pedersen et al. 2007) and leakage for unitaries; process fidelity, average gate
  fidelity and leakage for leaky channels (Wood and Gambetta 2018).
- `qenvs.models.custom.HamiltonianModel.from_operators`: bring your own Hamiltonian from
  NumPy, JAX, dynamiqs or QuTiP operators, validated at construction.
- `qenvs.validation.generic.model_checks` and `qenvs validate --model module:attr`
  (JSON error code `invalid_model`): physics and numerics checks for any model.
- `GymnasiumEnv(normalize_actions=True)` and `qenvs.wrappers.vector.GymnasiumVectorEnv`
  (batched gymnasium VectorEnv on one `jit(vmap(step))`).
- Guides: bring your own Hamiltonian, RL libraries. Model page for the transmon.
- Per-task units metadata in the registry (`TaskSpec.units`).
- `qenvs run --policy reference` runs a task's registered reference solution (pi pulse,
  STIRAP pair, Gaussian DRAG); `qenvs info` reports units and whether one exists.
- `Environment.info(state)`: public access to the diagnostics of a state.
- Tutorial: an X gate on a transmon (`examples/tutorial_transmon_x_gate.py`).
- 14 transmon validation checks (67 in total), all passing in float32 and float64.
- `examples/benchmark_battery.py`: charging benchmark on the battery tasks with a
  provable optimum for closed resonant variants, a single-pulse physical baseline,
  GRAPE, PPO and random pulses; results in `docs/benchmarks.md`.
- `run_grape` returns the optimised pulse (`best_pulse`) and `run_ppo` the deterministic
  policy pulse (`policy_pulse`).
- Review log page with the counterexamples found in adversarial review and the checks
  that now guard against them.

### Changed

- Dependency range widened: `jax>=0.4.36,<0.11` (was `<0.8`); jax 0.8 to 0.10 are tested.
  Lower bounds added for `equinox`, `numpy` and the dev tools; `qutip>=5.1` (5.0 imports
  setuptools at runtime without declaring it).
- CI tests Python 3.11, 3.12, 3.13 on Linux, Python 3.12 on macOS, and the lowest allowed
  versions of every direct dependency.
- The package ships a `py.typed` marker.

### Fixed

- Six test assertions were always true (`.isket` / `.isdm` not called); they now check,
  which exposed and corrected a stale expectation in the Lambda task test.
- `qenvs run` reported integer model parameters such as `levels` as floats.
- `run_ppo`: the discount factor was named `gamma`, which captured the `gamma` emission
  rate of `battery/Dicke-v0` so that PPO trained on the wrong environment. Renamed to
  `discount`; a test rejects any example argument that shares a name with a task kwarg.

## [0.1.0] - 2026-10-14

First release with a model zoo.

### Added

- `battery/TwoLevel-v0`: open qubit battery (`QubitBattery`) with a thermal bath
  (T1 at occupation `n_th`) and pure dephasing; energy or ergotropy reward.
- `battery/Dicke-v0`: collective battery (`DickeBattery`), N cells and one cavity
  mode in the permutation-symmetric subspace, Tavis-Cummings (`rwa=True`) or full
  Dicke (`rwa=False`) coupling, collective cavity loss, emission and dephasing.
  Energy and ergotropy are evaluated on the reduced cell state.
- `transfer/LambdaSTIRAP-v0`: three-level Lambda system (`LambdaSystem`) with pump
  and Stokes controls and spontaneous emission; `stirap_pulses` helper.
- `BatteryCharging` environment shared by all battery models, and the
  `Model.battery_reduced` hook for composite batteries.
- 44 new validation checks (53 in total) with closed-form references, physical
  constraints, solver convergence and QuTiP cross-checks; every check passes in
  float32 and float64. `qenvs validate` reports skipped checks (QuTiP not
  installed) as SKIP.
- Baselines: `examples/grape_jax.py` (open-loop Adam through `env.rollout`),
  `examples/ppo_jax.py` (vectorised PPO), `examples/benchmark.py`, and the
  benchmark page.
- Model documentation pages with Hamiltonians, assumptions, validity limits and
  measured validation tables.
- Validation report page regenerated by every documentation build, and
  `qenvs validate --markdown`.
- Logo, favicon and architecture diagram.

### Fixed

- Fidelity to a pure target is now `<t|rho|t>`, which is exact and has a finite
  gradient on density matrices (the general square-root formula returned NaN
  gradients for open systems).
- `qenvs run` works for battery tasks.

## [0.0.1] - 2026-10-13

Skeleton release: `qubit/StateTransfer-v0`, functional environment API,
Gymnasium adapter, JSON command-line interface, physics validation framework.

[0.3.2]: https://github.com/beomdo-park/QEnvS/compare/v0.3.2a1...v0.3.2
[0.3.2a1]: https://github.com/beomdo-park/QEnvS/compare/v0.3.0...v0.3.2a1
[0.3.0]: https://github.com/beomdo-park/QEnvS/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/beomdo-park/QEnvS/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/beomdo-park/QEnvS/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/beomdo-park/QEnvS/releases/tag/v0.0.1
