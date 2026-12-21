# Pulses for hardware toolchains

`qenvs.pulses` turns the actions of a rollout (an optimised or hand-made open-loop pulse)
into a record you can store, hand to a colleague and feed to a hardware or pulse-level
toolchain: samples, sample period, channel names, units and provenance in one immutable
object, with lossless JSON and NPZ files, exact refinement onto a finer sample grid, zero
padding to the granularity of an arbitrary waveform generator (AWG), and the conversion
between rad/ns and MHz. `Transmon.from_properties` builds a transmon from device
parameters. Nothing here imports Qiskit or talks to hardware.

!!! warning "Units"
    For the transmon tasks the actions are **angular frequencies in rad/ns**, time is in
    **ns**, and the Rabi frequency is $\Omega/2\pi$. A constant $\Omega = \pi/20$ rad/ns for
    20 ns is a pi pulse and a **25 MHz** Rabi frequency. Tasks in units of the transition
    frequency (qubit, battery, lambda system) give `'dimensionless'` pulses whose `dt_ns`
    field holds the period in units of $1/\omega_0$; the MHz helpers refuse them.

## Export a GRAPE pulse in MHz on a 2/9 ns grid

The example optimises a 40 ns X gate on a 2 ns control grid, refines it to a 2/9 ns
hardware sample period, pads it to a multiple of 16 samples and prints the amplitudes in
MHz (float64, CPU; `examples/grape_jax.py` on the path):

```python
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import qenvs
from grape_jax import run_grape
from qenvs.pulses import Pulse

task, kw = "transmon/XGate-v0", {"horizon": 20, "dt": 2.0}  # 40 ns on a 2 ns grid
g = run_grape(task, steps=300, lr=0.1, seed=0, **kw)
env = qenvs.make(task, **kw)
state, _ = env.rollout(np.asarray(g["best_pulse"]))
fidelity = float(env.fidelity(state.qstate))  # 1 - F about 6e-16

pulse = Pulse.from_actions(g["best_pulse"], env.dt, task_id=task, task_kwargs=kw, fidelity=fidelity)
hw = pulse.resample(2 / 9)  # 20 x 9 = 180 samples of 2/9 ns, exact (sample-and-hold)
awg = hw.pad(multiple=16)  # 192 samples; metadata['unpadded_n_samples'] = 180

rabi_mhz = awg.rabi_mhz()  # (192, 2) array, columns I and Q, in MHz
print(awg.channels, awg.dt_ns, np.abs(rabi_mhz).max())  # ('I', 'Q') 0.2222... 49.02

pulse.to_json("xgate.json")  # lossless; Pulse.from_json("xgate.json") reads it back
awg.to_npz("xgate_awg.npz")  # NumPy archive, no pickle
```

* **Channels and units** come from the task: `Pulse.from_actions(..., task_id=...)` reads
  `registry[task_id].units` (a task whose time unit is ns is in rad/ns, every other task is
  dimensionless) and names the two controls of a `Transmon` task `('I', 'Q')`. Other tasks
  get `'u0'`, `'u1'`, ... Without a `task_id` the units default to `'rad/ns'` (assumed, not
  checked) unless you pass `units=`.
* **Provenance** is kept in `pulse.metadata`: `task_id`, `task_kwargs`, `qenvs_version`, the
  JAX `precision` in effect when the pulse was recorded (`'float64'` or `'float32'`) and
  anything you add (`fidelity=...`). Metadata must be JSON-compatible; numpy scalars and
  arrays are converted, other objects (such as a dynamiqs `method`) raise `TypeError`
  naming the offending key. After `resample` the `task_kwargs` still describe the original
  task; `metadata['resampled']` records the factor.
* **Files.** The JSON document has `"schema": "qenvs.pulse/v1"`, `dt_ns`, `channels`,
  `units`, `samples` (a list of rows) and `metadata`. Floats are written with their shortest
  round-trip representation, so JSON and NPZ round trips reproduce the samples bit for bit
  (checked, including signed zero and subnormals). Other schema versions are rejected.
* **Back into QEnvS.** `pulse.to_actions()` returns the `(n, channels)` float64 array for
  `env.rollout`. Samples must be real: complex input raises `TypeError` (pass I and Q as two channels). `Pulse.from_rabi_mhz(table_mhz, dt_ns)` builds a rad/ns pulse from a table
  of Rabi frequencies in MHz.

### Resampling is exact, within a stated condition

A piecewise-constant pulse held for `dt` is the same function of time as the same samples
repeated `k` times and held for `dt/k`. `resample(sample_dt_ns)` does exactly that, so the
refined pulse gives the same propagator on the finer grid. It requires
`dt / sample_dt` to be an integer within $10^{-9}$ relative (2 ns on 2/9 ns is 9). A
non-integer ratio or a coarser grid raises `ValueError`: no interpolation, no filtering, no
silent change of the waveform. The new period is `dt / k`, which can differ from the number
you typed by one rounding error.

Measured (`tests/test_pulses.py`; random full-range pulse, final map of the environment on
the original grid against the grid refined by $k$ with `horizon * k` steps and `dt / k`):

| task | $k = 2$ | $k = 9$ | $k = 16$ | float32, worst of the three |
|---|---|---|---|---|
| `transmon/XGate-v0`, closed | 1.9e-15 | 5.9e-15 | 7.6e-15 | 9.6e-6 |
| `transmon/XGate-v0`, `t1_us=30, t2_us=25` | 1.7e-15 | 6.8e-15 | 1.3e-14 | 1.2e-5 |
| `qubit/StateTransfer-v0`, closed, `Expm()` | 1.3e-15 | 1.7e-15 | 4.3e-15 | 8.3e-7 |
| `qubit/StateTransfer-v0`, `gamma1=0.3, gamma_phi=0.2`, `Expm()` | 3.3e-16 | 5.0e-15 | 8.1e-15 | 1.1e-6 |

The test requires $10^{-12}$ in float64 and $10^{-4}$ in float32 (single-precision matrix
exponentials accumulate rounding over the steps). Tiling instead of holding, or forgetting
to divide `dt`, give errors above $10^{-2}$ and fail the same test.

!!! note "Use an exact solver for the comparison"
    `qubit/StateTransfer-v0` integrates each step with adaptive `Tsit5()` by default, whose
    tolerance is about $10^{-6}$, so two grids of the same pulse differ at that level even
    though the pulse is identical. Pass `method=dq.method.Expm()` to the task (as above) to
    see the exact agreement. The transmon gate tasks use `Expm()` already.

### Padding

`pad(n_samples)` appends zeros up to a total length, `pad(multiple=16)` up to the next
multiple (AWG granularity); the original length stays in `metadata['unpadded_n_samples']`.
The area is unchanged. Resample first and pad second: `resample` multiplies an existing
`unpadded_n_samples` by the refinement factor, so the record keeps counting samples of the
current grid in either order, but the padding length you choose is always in samples of the
grid it is applied to.

The padded pulse has the same map in QEnvS only if idle time is harmless. With zero
detuning in a closed system the computational block of the propagator and the gate fidelity
and leakage are unchanged to $10^{-12}$ (3 levels, checked; the block is identical). Two
things make the idle samples act:

* **Drift.** With a detuning of 10 MHz the drift acts during the 16 padded samples and the
  2x2 block changes by 0.2 (largest matrix element).
* **Decay.** In an open system T1 and T2 decay also acts during the padded samples. For
  `transmon/XGate-v0` with `t1_us=30, t2_us=25` the padded 2x2 block of the 9x9 map differs
  from the unpadded one by about $1.2\times10^{-4}$ (reference pulse refined to 2/9 ns and
  padded from 144 to 160 samples; `test_pad_in_an_open_system_lets_t1_t2_act_on_the_padding`).

On hardware the idle samples do not advance a frame the way a simulation does, so decide
whether your toolchain wants the padding in front of or behind the gate and how the frame
is tracked.

### Amplitude bound

`env.rollout` clips every action to $\pm$`action_bound` (50 MHz for the transmon tasks).
A `Pulse` does not know that bound: samples above it are stored as given and the simulation
would silently use the clipped value. Before simulating or exporting, compare
`pulse.rabi_mhz().max()` (or `np.abs(...)`) with the bound; the test
`test_rollout_clips_actions_to_the_bound` pins the behaviour.

## Device parameters

```python
from datetime import datetime

import qenvs
from qenvs.models.transmon import Transmon
from qenvs.pulses import parse_properties

stamp = datetime.now()  # the timestamp slot of Qiskit's (value, timestamp) tuples

# (a) explicit units in the key names
m = Transmon.from_properties(
    {"frequency_ghz": 4.9, "anharmonicity_ghz": -0.33, "t1_us": 120.0, "t2_us": 85.0}
)

# (b) SI values shaped like Qiskit's BackendProperties.qubit_property(q): seconds and hertz,
#     each a bare number or a (value, timestamp) tuple
props = {
    "T1": (120e-6, stamp),
    "T2": (85e-6, stamp),
    "frequency": (4.9e9, stamp),
    "anharmonicity": (-0.33e9, stamp),
}
m = Transmon.from_properties(props, levels=3, detuning_ghz=0.0)
# Transmon(anharmonicity_ghz=-0.33, t1_us=120.0, t2_us=85.0)

freq_ghz = parse_properties(props).frequency_ghz  # 4.9: not part of the model, keep it as metadata

# a task from the result: the registered factories take kwargs, so pass the fields on
env = qenvs.make(
    "transmon/XGate-v0",
    anharmonicity_ghz=m.anharmonicity_ghz,
    t1_us=m.t1_us,
    t2_us=m.t2_us,
)
```

Conversions are seconds to microseconds ($\times 10^6$) and hertz to gigahertz
($\times 10^{-9}$); `tests/test_pulses.py` checks them against hand values (120 us, 85 us,
4.9 GHz, -0.33 GHz from the SI numbers above) and that the environment built from the
properties has the same drift, jump operators, superoperator and fidelity as one built from
the explicit kwargs (agreement 1e-13).

* **Frequency** is accepted and not used: the model is in the rotating frame of the drive,
  so only the detuning matters. Pass it as `detuning_ghz` (qubit minus drive frequency).
* **T2 greater than 2 T1** raises `ValueError`. Measured T2 can exceed $2 T_1$ within its
  error bar on real calibration data; the message says so and suggests clipping
  (`min(t2, 2 * t1)`) rather than doing it silently.
* **Missing anharmonicity** keeps the model default (-0.34 GHz) and emits a `UserWarning`.
  A positive anharmonicity also warns (the sign is kept). A missing `t1_us` or `t2_us`
  means no dissipation from that source: only T1 gives $T_2 = 2T_1$, only T2 gives
  $T_1 = \infty$ (see the [transmon page](../models/transmon.md)).
* **Ambiguity is an error.** The same quantity in both forms (`t1_us` and `T1`), or an
  unrecognised unit suffix (`t1_ms`, `frequency_mhz`), raises instead of guessing units.
  Unrelated keys, such as readout errors, are ignored.
* **Qiskit.** `BackendProperties.qubit_property` stores SI values (the library converts the
  calibration units with SI prefixes; verified in the Qiskit 1.4 source,
  `qiskit/providers/models/backendproperties.py` and `qiskit/utils/units.py`). That class
  belongs to `BackendV1`, which Qiskit 2.0 removed (2.0 release notes), so with a current
  Qiskit read the numbers from the backend target and put them into a dict yourself;
  nothing here depends on the Qiskit version.

## Verify a stored pulse

`qenvs verify-pulse` replays a pulse file and reports, per check, the measured error, the
tolerance and a status. It answers whether the stored result is reproduced and independent of
the numerics, the truncation and the model's conventions; it does not judge the pulse (a pulse with fidelity 0.5 that replays exactly
passes).

```bash
qenvs verify-pulse x_gate.json --bits 12          # table; --json for the full report
```

```python
from qenvs.pulses import Pulse
from qenvs.verify import verify_pulse

report = verify_pulse(Pulse.from_json("x_gate.json"), bits=12)
report.stage_status  # verdict of the implemented checks: "pass", "fail", "error", "incomplete"
report.status  # verdict against the whole design; "incomplete" while checks are pending
report.check("solver").error  # measured error of one check
```

The environment is rebuilt from `metadata['task_id']` and `metadata['task_kwargs']`, with the
horizon and step taken from the pulse; pass `env=` for a custom model. The checks of this
version:

* `record`: the task settings against the samples, with resampling and padding verified
  against the samples (each resampled block repeats one sample, the padded tail is zero, the
  unpadded length matches the task); malformed records fail instead of being corrected.
  Channel names that differ from the task's are reported as a warning, since channels are
  replayed by position.
* `recorded_value`: the objective stored in the metadata (`fidelity`, or `energy` and
  `ergotropy` for battery tasks) against a replay of the unpadded part; the padded objective
  is reported separately, because idle time under the drift and decay changes it. A value
  recorded in the precision of the replay is held to that precision's tolerance, one
  recorded in the other precision to the measured float32 against float64 difference; when
  `metadata['precision']` is absent, an error between the two is reported as `info`.
* `bounds`: the stored samples against the amplitude bound, which the replay would clip.
* `solver`: a second propagation without dynamiqs, one `scipy.linalg.expm` per sample in double
  precision (Lindblad generator for open models), compared on the state or on the map's
  computational inputs, with the env's result also checked for norm, trace, Hermiticity or
  isometry.
* `grid`: the pulse refined exactly onto a 2x and 4x finer grid.
* `truncation`: gate tasks on transmons replayed with one and two more levels per transmon.
  The fidelity, the map on the computational subspace and the leakage must change by less
  than the accuracy limit from the task's cut to the next, and the change must not grow at
  the cut after that. Large leakage with a converged result passes. The report also gives
  the largest leakage and the largest population of the top kept level inside the pulse, on
  a sub-grid refined until they converge. The CR reference pulse fails at the default 3
  levels: its fidelity changes by `3.6e-4` at 4 levels and by `2e-6` from 4 to 5, so use
  `levels=4` when the CR result must hold to `1e-4`.
* `quantum_channel`: gate tasks. Each input state (the 6 Pauli eigenstates for one qubit,
  the 60 stabiliser states for two) is evolved on its own and compared, before any
  averaging, with the env's map applied to it; the average of the state fidelities, which
  equals the average gate fidelity including leakage, is compared with the env's fidelity.
* `independent_model`: the pulse replayed in QuTiP on a model written from the model page
  with explicit matrices (Hamiltonian, collapse operators, initial state, target), so a wrong
  operator, sign or channel order in the replayed model fails. Implemented for
  `qubit/StateTransfer-v0`, `qubit/LandauZener-v0`, `transmon/XGate-v0`,
  `transmon/SXGate-v0` and `transmon/CRGate-v0`; it needs QuTiP (`qenvs[dev]`), and without
  it the check is `skip`, never a pass.
* `converter`: with `--bits`, the objective loss after rounding to the converter levels,
  against `--converter-tol` (default `1e-4`, a budget for fidelity; for battery tasks the
  loss is in energy units and the default is not calibrated to them).

Each check ends as `pass`, `fail`, `skip` (compute limit, a model without a jump-operator
list, or a tolerance above the accuracy limit), `n/a`, `info` (no tolerance to judge by) or
`error` (including any non-finite result; the report never contains NaN). The verdict of the
implemented checks, `stage_status`, is `error`, then `fail`, then `incomplete` when an
applicable check was skipped, unjudged or not selected (`--check NAME`), and `pass` only when
every applicable check ran and passed. The overall `status` is the same verdict against the
whole design: the Dicke truncation (`n_max`) and the independent models of the other tasks
are not implemented yet, so while either applies to the pulse (`pending` in the report) a
pulse that passes every implemented check is `incomplete`. Exit codes follow
the overall status: 0 pass, 1 invalid input, 2 usage error, 3 fail or error, 4 incomplete.

Tolerances are measured per model, precision and open or closed dynamics
(`qenvs.verify.TOLERANCES`; measurements in `docs/design/pulse-verification.md`, repeated by
`scripts/verify_tolerances.py`). A model that was not measured gets no tolerance: its checks
report the error as `info` unless you pass `tolerances={"solver": ..., "grid": ...,
"recorded_value": ...}`. A tolerance above `accuracy_limit` (default `1e-4`) is not used to
pass: the check reports `skip` and advises float64. `quantum_channel` has its own measured
tolerance, `independent_model` uses the `solver` one, and `truncation` is a physical verdict against
the accuracy limit, with the `grid` tolerance as the numerical floor below which a growing
change counts as round-off. The command runs in float64; in float32 the CR gate's map is
reproduced only to about `1e-2`, so float32 verification of CR pulses ends `incomplete`; so does `solver` for the open Dicke battery, whose ODE replay is accurate to
about `2e-5` in units of energy (an energy-scaled limit for battery tasks comes later).

## What QEnvS does not do

* **No AWG transfer function.** The pulse is the ideal envelope of the model. Bandwidth,
  rise time, sample interpolation of the DAC, mixer imbalance, skew and distortion of the
  line are not modelled and not corrected.
* **No amplitude calibration.** Rad/ns and MHz are the model's units; the mapping from a
  Rabi frequency to a DAC amplitude (volts, or a fraction of full scale) is a measurement
  on your device. QEnvS never produces a calibrated amplitude.
* **No hardware transfer and no Qiskit dependency.** The library writes JSON and NPZ files
  and imports no Qiskit, Qiskit Pulse or vendor package. The I/Q convention is the one of
  the transmon page: lab-frame drive $\Omega_I\cos\omega_d t + \Omega_Q\sin\omega_d t$
  (our own derivation there, not compared with a vendor stack).
  Vendor tools may define Q with the opposite sign, or use a different frame; check one
  known pulse (a pi pulse on I) before trusting a long sequence.
* **No virtual Z, no frame tracking, no readout.** Fidelities are against the stated gate
  without frame updates.
* **Resampling only refines.** It does not coarsen, interpolate or filter.
* **Metadata is JSON.** Anything else has to be converted by the caller; NaN and infinity
  are rejected because JSON cannot represent them.

## Validation

All tests are in `tests/test_pulses.py` (30 tests, about 50 s on CPU), including a float32
subprocess run of the resampling gate. Each formula above is exercised numerically: the
MHz conversion by hand values (25 MHz for a 20 ns pi pulse, 50 MHz for the default action
bound) and by simulation (25 MHz held for 20 ns gives $F = 1$ on a two-level transmon,
20 MHz does not), the SI conversions by hand values, the resampling by the table above and
the padding statement by the 3-level and detuned runs.
