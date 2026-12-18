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

    qenvs.verify.verify_pulse(pulse, env=None, *, bits=None, converter_tol=1e-4, checks=None)
        -> VerificationReport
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
`horizon` times `factor`, and every padded sample is zero. A mismatch that these entries do not
explain fails.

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
| closed-system gate | `1 - |Tr(U_a^dag U_b)| / d` on the full space |
| open-system gate | largest entry of the difference of the superoperators |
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
| `skip` | optional dependency missing or compute limit reached |
| `n/a` | does not apply to this pulse or task (for example `recorded_value` without a stored value, `converter` without `bits`) |
| `info` | reported without a tolerance (`robustness`) |
| `error` | the check itself failed (NaN in the result, solver failure) |

The overall status is decided in this order: `error` if any check errored, else `fail` if any
check failed, else `incomplete` if an applicable acceptance check was skipped or not selected
(`checks` given as a subset), else `pass`. The report gives the coverage as applicable
acceptance checks run over applicable acceptance checks, and lists the checks that this version
does not implement yet. `checks=[]` and unknown check names raise `ValueError`. A missing QuTiP
is never a pass.

The command exits with 0 for `pass`, 1 for invalid input (a structured error with `--json`, as
for the other commands), 2 for `fail` or `error`, and 3 for `incomplete`.

The report is plain data (JSON) with a schema version, the pulse's SHA-256, the task id and the
kwargs actually applied, solver settings, precision and backend, package versions, and per
check the error, the tolerance, the status and the run time.

### Tolerances

Tolerances are set per model and precision from measurements on the reference pulses, with a
documented margin, as in `qenvs validate`; no value is fixed in this design and none is relaxed
to make a reference pulse pass. The command runs in double precision, like `qenvs validate`;
float32 is tested through the Python API.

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

(none yet)
