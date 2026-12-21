# Independent verification of control pulses

Status: Accepted
Owner: @beomdo-park
Issue: #23

## Problem

`qenvs validate` checks the simulator: closed-form results, physical constraints and solver
convergence for each model. It says nothing about one optimised pulse. An optimiser reports the
objective computed by the simulator it optimised against, and several errors leave that number
high while the pulse is wrong or fragile: an integrator that steps over a short pulse, a Hilbert
space cut too small for transient leakage, a pulse outside the amplitude bound or not
representable by the converter, a sign, frame or channel convention that differs from the
documented model, a record whose task settings no longer match its samples, and high
sensitivity to the device parameters. Today each of these is checked by hand, or not at all.

## Decision

One function and one command that replay a stored pulse and report, per check, the measured
error, the tolerance and a status:

    qenvs.verify.verify_pulse(pulse, env=None, *, bits=None, converter_tol=1e-4, checks=None,
                              tolerances=None, accuracy_limit=1e-4) -> VerificationReport
    qenvs verify-pulse PULSE.json [--bits N] [--converter-tol X] [--check NAME ...] [--json]

A passing report means the stored pulse is reproduced and its result does not depend on the
numerics, the truncation or the representation. It does not mean the pulse is good: a pulse
with fidelity 0.5 that replays exactly passes. A performance threshold is out of scope.

### Rebuilding the environment

The environment comes from `metadata['task_id']` and `metadata['task_kwargs']`, with the
horizon and step size taken from the pulse itself (`n_samples`, `dt_ns`) through the task's
`horizon` and `dt` kwargs. A pulse without `task_id` needs `env`, whose `horizon` and `dt` are
replaced in the same way; without either the call raises `ValueError`. Channel count and units
are compared with the task's.

`Pulse.resample` keeps the original `task_kwargs` and records `metadata['resampled'] =
{factor, from_dt_ns}`; `Pulse.pad` records `metadata['unpadded_n_samples']` and appends zeros.
The `record` check verifies these entries against the samples, not only their presence:
`dt_ns * factor` equals `from_dt_ns` and the task's `dt`, the unpadded length equals the task's
`horizon` times `factor`, each resampled block repeats one sample `factor` times, and every
padded sample is zero. `factor` must be a positive integer, `from_dt_ns` a positive time and
`unpadded_n_samples` an integer from 1 to `n_samples`; a malformed entry fails and is never
replaced by a plausible value. A mismatch that these entries do not explain fails. Channels
are replayed by position; names that differ from the task's are reported as a warning.

### The compared quantity

Every check compares the task's objective, the quantity its reward is built from, through one
interface: `fidelity` for gate and state-transfer tasks, `energy` or `ergotropy` for battery
tasks (the env's `reward`). The interface is general from the first stage; battery and custom
models are completed in the third. Each check also compares the physical result the objective
comes from, because two replays can agree on the objective and disagree on the state:

| Result | Distance |
|---|---|
| pure state | `1 - |<a|b>|`, invariant under a global phase |
| density matrix | trace distance |
| closed-system gate | `1 - |Tr(U_a^dag U_b)| / k` over the columns of the `k` computational inputs, every output row included |
| open-system gate | largest entry of the difference of the superoperators over the columns of computational inputs `|i><j|` |
| battery | energy and ergotropy, plus the trace distance of the final state |

### Padding and the recorded value

Padded samples are idle time: the drift and, in an open system, the dissipation act during
them, so the objective of a padded pulse legitimately differs from the value recorded before
padding. `recorded_value` therefore compares the recorded objective with a replay of the
unpadded part only, and reports the objective of the whole padded pulse separately. The other
checks replay the whole pulse, as hardware would.

### Checks

| Check | What it compares | Catches |
|---|---|---|
| `record` | `task_kwargs` against `n_samples`, `dt_ns`, channel count and units, with resampling and padding verified against the samples | stale or hand-edited records |
| `recorded_value` | the objective stored in the metadata against a replay of the unpadded part, when a value is stored | wrong task kwargs, edited or mislabelled pulses, samples converted with the wrong unit |
| `solver` | a second propagation outside dynamiqs (below) | integrator errors, skipped short pulses |
| `grid` | the pulse refined exactly onto a 2x and 4x finer grid (`Pulse.resample`) and replayed | step-size dependence |
| `truncation` | the objective, the final state or channel on the computational subspace, and the leakage, at the task's cut, `levels + 1` and `levels + 2` (transmon models) or larger `n_max` (Dicke models) | results that change when the cut grows |
| `quantum_channel` | gate tasks: each input state evolved on its own, against the env's map applied to it | errors in the map or superoperator path, transposed indices |
| `bounds` | the stored samples against the task's amplitude bound; the replay's clipping is recorded | over-bound pulses that the replay would clip silently |
| `converter` | with `bits`, the objective after `quantize` to the converter levels; also whether the samples already lie on the levels | pulses that need more resolution than the converter has |
| `robustness` | for each declared parameter with `w_ref > 0`: the exact first and second derivatives of the objective, and the objective at 0.5, 1 and 2 reference widths on each side | fragile optima, including those with zero first derivative |
| `independent_model` | an optional QuTiP run of the model page, written with explicit matrices: Hamiltonian, collapse operators, initial state, target, basis order and units | convention and plumbing errors in the model |

**Independent solver.** Every registered env holds the controls constant over a sample, so the
exact propagation is a product of matrix exponentials, one per sample, computed with
`scipy.linalg.expm` in double precision from the model's `drift()`, `controls()` and
`jump_ops()` converted to NumPy. Closed models use `U_k = expm(-i H_k dt)` on the state or the
map. Open models use the Lindblad generator in the column-stacking convention of
`qenvs.gates` (`vec(rho)[i + d j] = rho[i, j]`, so `vec(A rho B) = (B^T kron A) vec(rho)`):

    L = -i (I kron H - H^T kron I)
        + sum_k [ conj(L_k) kron L_k - (1/2) I kron (L_k^dag L_k) - (1/2) (L_k^dag L_k)^T kron I ]

and `S_k = expm(L dt)`. No dynamiqs code is used on this path. The samples are clipped to the
bound as the env does, so the two paths replay the same physical pulse. The dimension limit
counts the Hilbert dimension `d` for closed models and the Liouville dimension `d^2` for open
ones; it is set in the implementation from measured memory and time, and a model above it
reports `skip` with the reason. SciPy becomes a direct dependency; it adds nothing to an
installation, because JAX already requires `scipy>=1.14`.

**Channel check.** The inputs are the 6 Pauli eigenstates for one qubit and the 60 two-qubit
stabiliser states for two, placed in the computational subspace. The check compares, input by
input, the output density matrix (trace distance) and the state fidelity with the ideal output,
before any averaging, so channels with the same average fidelity but different outputs are
told apart. The average of the per-input fidelities over these 2-designs equals the Haar
average used by `qenvs.gates` (Wood and Gambetta 2018), including leakage, and is compared with
the task's value as well. Outputs are never projected and renormalised, so leakage stays
visible. Multi-transmon models give the computational subspace explicitly (`subspace`), since
its indices change with the cut.

**Truncation criterion.** The check passes when the result has converged in the cut, not when
leakage or fidelity is small: the change of the objective, of the state or channel on the
computational subspace and of the leakage from the task's cut to the next one must be within
tolerance, and the change to the cut after that must not be larger. Large leakage with a
converged result passes; a small objective change that grows with the cut fails. The largest
leakage and the largest top-level population over the pulse are evaluated on a sub-grid inside
each sample and reported with the sub-grid at which they converged.

**Robustness.** A perturbation that would leave the parameter's support is not evaluated and
is marked as outside the support. `w_ref` is the model's reference width, a typical device
spread, and not a measured uncertainty of any device; the report says so. A parameter the model
cannot differentiate gets central finite differences with the step recorded.

**Converter.** `converter` fails when the objective loss after rounding exceeds
`converter_tol` (default `1e-4`, an error budget of the order of a good single-qubit gate; set
it to the budget of the experiment). A pulse that needs more resolution than `bits` gives must
fail; the default is not relaxed to let reference pulses pass at low `bits`.

### Statuses and report

Each check ends in one status:

| Status | Meaning |
|---|---|
| `pass` | ran, within tolerance |
| `fail` | ran, outside tolerance |
| `skip` | optional dependency missing, compute limit reached, or a tolerance above the accuracy limit |
| `n/a` | does not apply to this pulse or task (for example `recorded_value` without a stored value, `converter` without `bits`) |
| `info` | reported without a tolerance (`robustness`, a model without measured tolerances, a recorded value whose precision is unknown and whose error lies between the two tolerances) |
| `error` | the check itself failed (NaN in the result, solver failure) |

The overall status is decided in this order: `error` if any check errored, else `fail` if any
check failed, else `incomplete` if an applicable acceptance check was skipped, unjudged
(`info`), not selected (`checks` given as a subset) or not implemented yet, else `pass`. The
report gives the coverage as applicable acceptance checks run over applicable acceptance
checks, pending ones included, and separately `stage_status` and `stage_coverage`, the same
verdict over the checks the installed version implements, so an early stage can be used
without overstating what was verified. `pending` lists the applicable acceptance checks that
are not implemented: `truncation` for models with a cut (`levels`, `n_max`),
`quantum_channel` for gate tasks and `independent_model` for every model until its QuTiP
page exists. `checks=[]` and unknown check names raise `ValueError`. A missing QuTiP is never
a pass.

Every replay, on either path, is checked for finite states, maps and objectives; a non-finite
value makes the check `error`, and the report holds `null` in its place, so the report is
standard JSON (no NaN or Infinity).

The command exits with 0 for `pass`, 1 for invalid input (a structured error with `--json`, as
for the other commands), 3 for `fail` or `error`, and 4 for `incomplete`; 2 stays argparse's
usage error.

The report is plain data (JSON) with a schema version, the pulse's SHA-256, the task id and the
kwargs actually applied, whether a caller's env replaced the task's, the model's class and
scalar parameters (defaults included), the env's integration method and settings, the
precision of the replay and the recorded precision, the accuracy limit, the version of the
tolerance tables, backend and package versions (NumPy and SciPy included), and per check the
error, the tolerance, its source (measured or given), the status and the run time.

### Tolerances

Tolerances are set per model and precision from measurements on the reference pulses, with a
documented margin, as in `qenvs validate`; no value is fixed in this design and none is relaxed
to make a reference pulse pass. The command runs in double precision, like `qenvs validate`;
float32 is tested through the Python API.

Numerical tolerances are kept apart from the accuracy a study needs. `accuracy_limit` (default
`1e-4`, the scale of a good gate's error budget) is the largest tolerance a check may pass
with; a check whose measured tolerance is larger reports `skip` and advises float64, so a
precision too coarse for the model ends `incomplete` and never passes on a widened tolerance.
A model without measured tolerances is not given another model's: its checks report the
measured error as `info` unless the caller passes `tolerances`.

`recorded_value` distinguishes the precision the value was recorded in
(`metadata['precision']`, written by `Pulse.from_actions`) from the precision of the replay.
The same precision is held to the `grid` tolerance, the scale of the solver's own error; the
other precision to the measured float32 against float64 difference of the objective. Without
a recorded precision an error within the first passes, one beyond the second fails, and one in
between is `info`.

`solver` compares the physical result, the objective and the physical constraints of the env's
result (norm of a ket; trace, Hermiticity and positivity of a density matrix; isometry of the
computational columns of a unitary; trace preservation of a superoperator), each reported, and
passes when all three are within the tolerance: an overlap distance alone is zero for a state
scaled by 1.01.

### What the checks cannot detect

- A pulse whose samples were clipped before it was stored: the original amplitudes are gone,
  so `bounds` sees a pulse inside the bound.
- A pulse whose samples, units label and recorded value are all consistently wrong.
- Non-finite samples never reach the checks: `Pulse` rejects them, and the command reports a
  structured input error.

### Validation gates

- **Error injection.** For pulses of `transmon/XGate-v0`, `qubit/StateTransfer-v0` and
  `qubit/LandauZener-v0` (and a battery task in the third stage), a test suite injects one
  error at a time, each of which must be flagged by the check named for it:

  | Injected error | Check |
  |---|---|
  | stored fidelity edited | `recorded_value` |
  | `dt` changed in `task_kwargs` without the samples | `record` |
  | a padded tail that is not zero, or a wrong `unpadded_n_samples` | `record` |
  | samples converted from MHz as if they were rad/ns, recorded value kept | `recorded_value` |
  | coarse integrator over a pulse with a short spike | `solver` |
  | two levels instead of three | `truncation` |
  | transposed superoperator in the map path | `quantum_channel` |
  | over-bound samples stored, which the replay clips | `bounds` |
  | a pulse that only works at full resolution, with low `bits` | `converter` |
  | I and Q channels swapped in the replayed model | `independent_model` |
  | detuning sign flipped in the replayed model | `independent_model` |
  | a solver that returns NaN | `error` |
  | NaN in a pulse JSON file | input error, exit code 1 |

  Sign, phase and channel errors are invisible on symmetric pulses, so these injections use
  asymmetric pulses that are sensitive to them. Each stage tests the injections of the checks
  it implements.
- **No false alarms.** Reference pulses of every registered task with a reference policy pass
  every applicable acceptance check in float64 and in float32. `converter` is exempt at low
  `bits`, where a real loss must fail.
- **Padding.** A padded reference pulse passes `record` and `recorded_value`, and its padded
  objective is reported.
- **Robustness sanity.** A pulse whose first derivative is zero but whose second derivative is
  large is reported with the large curvature and the drop at one reference width.
- **Independence.** `solver` and `independent_model` share no integration code with dynamiqs;
  the QuTiP models are written from the model pages, not converted from the model's operators,
  so a wrong operator in the model is visible.

### Order of work

Three pull requests, each with its own gates:

1. Report schema, statuses and exit codes, environment rebuild, the objective interface,
   `record`, `recorded_value`, `bounds`, `solver`, `grid`, `converter`, the CLI.
2. `truncation`, `quantum_channel`, `independent_model` for the two-level, transmon and
   Landau-Zener models, their error injections.
3. `robustness`, battery objectives, custom models, the float32 and float64 runs over all
   reference pulses, final tolerances.

## Out of scope

- Proving that a pulse is optimal or robust in general; the report covers the checks it lists.
- Performance thresholds such as a minimum fidelity.
- Fitting or correcting pulses.
- Hardware transfer functions (bandwidth, delay): they belong to the control-response work of
  the next phase and can be added as a check afterwards.

## Implementation notes

Stage 1 (pull request #24).

**Measured errors.** Largest error per check over eleven calibration pulses per task
configuration: the reference pulse (a constant pulse at 0.3 of the bound for the Dicke tasks,
which have none), three uniform random pulses inside the bound (seeds 0, 1, 2), the first of
them padded by half its length, zero, the full bound, bang-bang (sign switch every sample), a
one-sample spike at the full bound and asymmetric channels (one random, one constant). Each
task runs at its default kwargs (closed) and with dissipation switched on (open: `gamma1 =
0.1, gamma_phi = 0.05` for the qubit models, `gamma_phi = 0.05` for Landau-Zener, `gamma =
0.05` for the Lambda system, `T1 = 50 us, T2 = 40 us` for the transmon, `T1 = 50 us` on both
transmons of the CR gate, `kappa = 0.1` for the Dicke battery; the local Dicke battery is
always open). `solver` is the largest of the distance, the objective error and the physical
constraints of the env's result. The last column is the largest float32 against float64
difference of the objective, which bounds a value recorded in the other precision.
`scripts/verify_tolerances.py` repeats the measurement and prints the tolerances, which are
ten times these values rounded up to 1, 2 or 5 times a power of ten, at least `1e-10`
(float64) or `1e-5` (float32):

| model | dynamics | solver f64 | grid f64 | solver f32 | grid f32 | objective f32 vs f64 |
|---|---|---|---|---|---|---|
| DickeBattery | closed | 3.5e-06 | 3.4e-06 | 3.2e-06 | 3.5e-06 | 7.1e-07 |
| DickeBattery | open | 1.6e-05 | 1.6e-05 | 1.5e-05 | 1.5e-05 | 4.9e-07 |
| DickeBatteryLocal | open | skip | 1.4e-14 | skip | 6.5e-06 | 9.5e-07 |
| LambdaSystem | closed | 2.0e-09 | 2.0e-09 | 7.2e-07 | 9.5e-07 | 6.8e-07 |
| LambdaSystem | open | 5.1e-08 | 5.1e-08 | 7.6e-07 | 8.9e-07 | 6.6e-07 |
| LandauZener | closed | 9.8e-07 | 9.7e-07 | 6.6e-07 | 7.7e-07 | 1.3e-06 |
| LandauZener | open | 2.3e-06 | 2.3e-06 | 2.5e-06 | 2.3e-06 | 6.5e-07 |
| QubitBattery | closed | 3.1e-11 | 3.1e-11 | 2.4e-07 | 1.3e-06 | 2.4e-07 |
| QubitBattery | open | 5.4e-10 | 5.4e-10 | 2.4e-07 | 2.2e-07 | 1.1e-07 |
| Transmon | closed | 5.6e-15 | 1.5e-14 | 8.0e-07 | 3.3e-06 | 8.9e-07 |
| Transmon | open | 3.6e-15 | 1.2e-14 | 4.7e-06 | 9.1e-06 | 1.2e-06 |
| TwoLevel | closed | 3.1e-11 | 3.1e-11 | 2.4e-07 | 1.3e-06 | 2.4e-07 |
| TwoLevel | open | 5.4e-10 | 5.4e-10 | 2.4e-07 | 2.2e-07 | 1.1e-07 |
| TwoTransmon | closed | 2.0e-13 | 1.5e-14 | 2.7e-04 | 7.6e-06 | 2.7e-04 |
| TwoTransmon | open | 8.0e-12 | 2.4e-14 | 8.8e-03 | 1.1e-05 | 2.2e-05 |

The float64 errors of the adaptive-ODE tasks (Landau-Zener, Lambda, Dicke) are those of the
default Tsit5 tolerances on hard pulses, not of the verification; the matrix-exponential tasks
(transmon) agree to round-off. In float32 the CR gate is reproduced only to `3e-4` in the map
(`9e-3` with dissipation), and its fidelity differs from float64 by up to `3e-4`. With the
default accuracy limit `1e-4`, `solver` reports `skip` for float32 CR pulses and for the open
Dicke battery (tolerance `2e-4`, in units of energy; the battery scale is part of stage 3),
so those verifications end `incomplete` instead of passing on a loose tolerance.

**Held-out pulses.** The tolerances were checked on pulses not used to set them, for every
task configuration in both precisions: two more random pulses (seeds 10, 11), a random pulse
twice as long, half the bound, bang-bang switching every three samples, two opposite spikes
and a sine (119 pulses per precision). No check failed; the largest error was 0.15 of its
tolerance in float64 and 0.25 in float32. A first calibration on five pulses (reference,
three random, one padded) failed this test: the open Lambda system under bang-bang reached
`5.08e-8` against `5e-8`, because the ODE error grows with the pulse's sign changes. The
calibration set was widened to the pulse kinds above and the held-out set replaced by new
pulses of the same kinds.

**Dimension limit.** `MAX_DENSE_DIM = 1024`: one `scipy.linalg.expm` of a dense complex
1024 x 1024 matrix took 0.56 s and 17 MB on 4 CPU cores (2048: 4.1 s and 67 MB), so a
64-sample pulse at the limit costs about half a minute per replay.

**Deviations, with reasons.**

- Maps are compared on the columns of computational inputs, not on the full space. In float32
  the CR gate with T1 differed from the independent superoperator by 7.4e-2 in the entry of the
  input `|00><22|`, a coherence of the second excited levels that no gate input reaches, while
  the fidelity agreed to 1.2e-7. Every output row, leakage included, is still compared.
- The independent path applies the amplitudes the env applies. `StateTransfer` and
  `BatteryCharging` cast actions to float32 before clipping, also with x64, so a float64 pulse
  is replayed with float32 amplitudes (an existing behaviour of the released envs, not changed
  here). Without the same cast a random float64 pulse on `qubit/StateTransfer-v0` failed
  `solver` by 3.5e-9 against 1e-10; `solver` now reports the rounding as
  `max_amplitude_rounding`.
- `bounds` ignores an excess of up to float32 machine epsilon relative to the bound: a float32
  optimiser stores `float32(0.1 pi)`, 2.8e-8 above the float64 bound, and some MHz conversions
  land one ulp above it.
- With a caller's `env`, `record` compares the pulse's horizon and period only with what
  `task_kwargs` states, since the env's own `horizon` and `dt` are replaced.
- Tolerances are keyed by model and by open or closed dynamics, and measured on random and
  padded pulses besides the reference: the first table, from reference pulses only, made
  ordinary pulses fail (for example the open CR gate at 3.3e-12 against 1e-12).
- Exit codes are 3 for `fail` or `error` and 4 for `incomplete`, not 2 and 3: argparse already
  exits with 2 on a usage error, for every command.
- `solver` reports `skip` for a model that gives no jump-operator list (the local Dicke
  battery, whose permutation-invariant representation has none); the design named only a
  missing dependency and a compute limit.
- A non-finite replay (state, map or objective) on either path makes the check `error`; a
  `task_kwargs` entry that the task rejects is an input error.

After the stage-1 review:

- The overall status covers the whole design: applicable acceptance checks that are not
  implemented yet are `pending` and keep it `incomplete`, while `stage_status` gives the
  verdict of the implemented checks. Without this a stage-1 report could pass, and the command
  exit with 0, before truncation or the independent model had been checked.
- A tolerance above the accuracy limit gives `skip`: the first table passed float32 open CR
  pulses with a `solver` tolerance of 0.1.
- `recorded_value` separates the recorded precision from the replay's: the first table
  applied the float32 CR difference (`5e-3`) to every CR value, so a float64 value edited by
  `1e-3` passed. `Pulse.from_actions` now records `metadata['precision']`; older pulses fall
  in the undecided band between the two tolerances.
- Models without measured tolerances get none (`info`) instead of the largest of the table.
- `record` checks the resampled blocks and the types and ranges of `factor`, `from_dt_ns` and
  `unpadded_n_samples`; before, a non-integer factor was truncated and a malformed
  `unpadded_n_samples` silently replaced by `n_samples`.
- Non-finite values are removed from the report (`null`), so it is standard JSON; the
  padded replay is checked as well.
- `solver` checks the physical constraints of the env's result: an overlap distance is zero
  for a state scaled by 1.01.
- In float32 GateControl applies float32 amplitudes, as the other envs do; the independent
  path casts them the same way.
- The converter's `on_levels` allows float32 rounding; the converter's loss for battery
  objectives is in energy units and its default budget is not calibrated to them (stage 3).

Stage 2.

**Scope.** `truncation` for gate tasks on models with `levels` (`Transmon`, `TwoTransmon`),
`quantum_channel` for gate tasks, and `independent_model` for `qubit/StateTransfer-v0`,
`qubit/LandauZener-v0`, `transmon/XGate-v0`, `transmon/SXGate-v0` and `transmon/CRGate-v0`
(`qenvs.verify.PAGES`). The Dicke cut (`n_max`) and the independent models of the other
tasks stay pending until the third stage, with the battery objectives.

**Reference pulses.** In float64 the reference pulses of the X and SX gates, closed and with
`T1 = 50 us, T2 = 40 us`, pass every check, so they verify as `pass` (exit code 0). From 3 to
4 levels their fidelity changes by `1.0e-7` (X) and `5.0e-9` (SX); the largest change on the
computational subspace is `5.5e-5`, an entry of the open X gate's superoperator. The CR
reference pulse fails `truncation` at the task's default cut of 3 levels: its fidelity
changes by `3.6e-4` from 3 to 4 levels (leakage by `2.5e-4`) and by `2.0e-6` from 4 to 5, so
the result is converged at 4 levels and not at 3. This is a property of the task's default
truncation, not a false alarm; the task is released and is not changed here. The largest
leakage inside the CR pulse is `8.4e-3` (the final leakage is `1.3e-4`).

**Deviations, with reasons.**

- `truncation` is judged against the accuracy limit. The design asks the change to be
  "within tolerance" without fixing one; a truncation change is a physical error of the
  model, not a numerical error of the replay, so a tolerance measured on the reference
  pulses would only repeat their own change. The `grid` tolerance of the model and
  precision is the numerical floor: the change to the second cut may exceed the first one
  only within that floor, since two round-off-level changes are not ordered. A model
  without a measured floor reports `info` unless `tolerances['grid']` is given: in float32
  an unmeasured transmon showed `5e-7` then `3.6e-6`, round-off that would otherwise read as
  a change growing with the cut.
- On the computational subspace a unitary block loses norm to leakage, so `truncation`
  normalises the overlap by the norms of the two blocks
  (`1 - |Tr(A^dag B)| / sqrt(Tr(A^dag A) Tr(B^dag B))`); the plain overlap of the design's
  table gave `4.4e-6` between two equal blocks of the X gate, its leakage. The leakage
  change is compared separately. Superoperator blocks keep the largest entry of the
  difference, which is first order in a phase where the unitary overlap is second order.
- `independent_model` uses the `solver` tolerance: it compares the env's replay with an
  exact piecewise-constant propagation in the same distances as `solver`. `quantum_channel`
  first did the same and failed on held-out pulses: in float32 three random CR pulses
  reached `1.6e-2` against the `solver` tolerance `5e-3`, because the trace distance of the
  output states is first order in an error of the map, where the overlap distance of a
  closed gate is second order. Its tolerance is now measured per model and precision on the
  calibration pulses of stage 1 and set by the same rule:

  | model | dynamics | measured f64 | tolerance f64 | measured f32 | tolerance f32 |
  |---|---|---|---|---|---|
  | Transmon | closed | 4.0e-15 | 1e-10 | 4.5e-06 | 5e-5 |
  | Transmon | open | 2.8e-15 | 1e-10 | 5.9e-06 | 1e-4 |
  | TwoTransmon | closed | 2.1e-11 | 5e-10 | 2.9e-02 | 5e-1 |
  | TwoTransmon | open | 1.5e-11 | 2e-10 | 1.2e-02 | 2e-1 |

  The float32 CR tolerances are above the accuracy limit, so the check reports `skip` there.
- `independent_model` propagates with QuTiP's `liouvillian` and `Qobj.expm`, one exponential
  per sample, exact for piecewise-constant controls; the check is meant to catch model
  conventions, and the integration is covered by `solver`. The operators, collapse
  operators, initial states and targets are written from the model pages; the parameter
  values are read from the documented task's model (`make(task_id, **task_kwargs).model`),
  so a caller's `env` whose model differs from the task fails. Its tolerance is the one of
  the documented model, so a replaced model of another class is judged and not reported as
  unmeasured.
- The average gate fidelity of `independent_model` is the mean of the state fidelities
  over the 2-design of `quantum_channel`, not the closed formula of `qenvs.gates`, so a
  wrong fidelity formula would also be visible; the two agree to `2e-14` on the CR
  reference pulse, which leaks.
- The peak leakage and top-level population are evaluated with SciPy at the task's cut, on
  `m = 1, 2, 4, 8, 16` steps per sample until both change by less than 1%; the X and SX
  reference pulses converge at `m = 2` and the CR pulse at `m = 4`.
- With dissipation, `truncation` of the CR gate replays a 625-dimensional superoperator at 5
  levels and takes about 90 s on 4 cores.

**Held-out pulses.** The held-out pulses of stage 1 (seven kinds, 70 pulses per precision
over the five tasks with a page, closed and open) were replayed with the shipped tables.
`quantum_channel` and `independent_model` did not fail on any of them; the largest error
was 0.15 of its tolerance in float64 and 0.16 in float32. `truncation` failed on all 42
transmon pulses in float64: random, bang-bang, spiked and sine pulses at the bound populate
the second excited level, and their results change by more than `1e-4` with the cut. In
float32 it agreed with float64 on every pulse except the seven open CR pulses, where the
`grid` floor `2e-4` is above the accuracy limit and the check reports `skip`.
