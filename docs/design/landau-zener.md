# Landau-Zener control task

Status: Accepted
Owner: @beomdo-park
Issue: #16

## Problem

QEnvS has no task in which the control competes with an avoided crossing. `TwoLevel` drives
the coupling `sigma_x` at fixed detuning; in the Landau-Zener problem the coupling is fixed and
the control is the energy bias. The model has closed forms for the sweep, for finite times and
for the bounded minimum time, so it is a strict test case for optimisers and for
control-hardware limits.

## Decision

### Model

`qenvs.models.LandauZener`, dimensionless, `hbar = 1`:

    H(t) = (delta / 2) sigma_x + eps(t) sigma_z / 2

`sigma_z = diag(1, -1)`, so index 0 is the lower diabatic state for `eps < 0` and index 1 for
`eps > 0`. Energies are in units of the reference gap (`delta = 1`), times in its inverse.

| field | meaning |
|---|---|
| `delta = 1.0` | minimum gap, `>= 0` (the task, its reference and `T_min` need `> 0`); randomisable, support `[0, inf)`, reference width 0.05 |
| `gamma_phi = 0.0` | pure dephasing in the diabatic basis, `sqrt(gamma_phi / 2) sigma_z` |
| `initial_angle = 0.0` | polar angle `a` of the initial state `cos(a/2) ket0 - sin(a/2) ket1` |
| `y_control = False` | adds the second control operator `sigma_y / 2` |

- `initial_angle = arctan(delta / eps0)` is the ground state at `eps = -eps0`; `0` is the
  diabatic state of the textbook sweep. The angle is a stored number, not a function of the
  current `delta`: under `ParameterRandomization` the endpoints stay those of the nominal
  device and only the dynamics changes. Recomputing the initial state from the sampled gap
  while the target stays nominal would mix two problems.
- `sigma_y / 2` is the operator counterdiabatic driving needs. For a sweep `eps(t)` the exact
  amplitude is `-delta eps'(t) / (delta^2 + eps(t)^2)`.
- Observables: `p1` and the Bloch components `sx`, `sy`, `sz`, so `info` and the
  `"expectations"` observation mode work as for the other models.
- `non_parameters`: `gamma_phi` (dissipation), `initial_angle` and `y_control` (structural:
  they fix the initial state and the number of controls).
- No relaxation in v0. A fixed jump operator `|0><1|` is not relaxation to the instantaneous
  ground state: it heats the system on one side of the crossing. Bias-dependent rates need
  time-dependent jump operators and their own design.

### Task

`qubit/LandauZener-v0`: from the ground state at `eps = -eps0` to the ground state at
`eps = +eps0`, built on the existing `StateTransfer` (reward = fidelity gain).

The task gets its own `units` entry: energy and time in units of the gap `delta` and its
inverse, control = bias `eps` multiplying `sigma_z / 2`.

Defaults: `horizon=25`, `dt=0.2`, `action_bound=5.0`, `delta=1.0`, `epsilon0=5.0`,
`gamma_phi=0.0`, `y_control=False`. `epsilon0` is the endpoint bias and may differ from
`action_bound`.

**The duration is part of the physics.** With `eps = 0` the state rotates about `x`, and at
`T = pi / delta` this maps the initial state exactly onto the target: an agent that outputs
zero scores 1. The default is therefore `T = 5`, where neither trivial policy works. Final
fidelities measured with a separate NumPy propagator (`delta = 1`, `eps0 = B = 5`, start 0.0385).
The local adiabatic sweep makes `eps / (delta^2 sqrt(delta^2 + eps^2))` linear in time
(Roland and Cerf); it and the linear sweep are sampled at step midpoints, the bang-off-bang
column as interval means:

| T | steps | zero action | linear sweep | local adiabatic sweep | bang-off-bang, then hold |
|---|---|---|---|---|---|
| 3 | 15 | 0.9952 | 0.3947 | 0.8988 | 0.999750 |
| 5 (default) | 25 | 0.3829 | 0.5338 | 0.9587 | 0.999750 |
| 10 | 50 | 0.9226 | 0.7866 | 0.9814 | 0.999750 |

The docs report the zero-action fidelity next to every result.

Reference policy: the time-optimal pulse below, sampled as interval means, then
`eps = +eps0` (the target is stationary there). `reference(env)` receives only the
environment, so it reads `eps0 = delta / tan(initial_angle)` from the nominal `env.model`.
It needs `delta > 0`, `eps0 = action_bound >= delta` and `T >= T_min`; otherwise it returns the
linear sweep. With `y_control=True` it returns a second, zero column. Gate: the reference
reaches `F >= 0.9997` on the default task (0.999750 measured).

### Closed forms used as checks

1. Asymptotic Landau-Zener: for `eps = v t` the probability of staying in the diabatic state is
   `P = exp(-pi delta^2 / (2 v))`. This holds for an infinite sweep only.
2. Finite sweep: compared with the parabolic-cylinder solution (Vitanov and Garraway 1996),
   never with formula 1. The difference is not a solver error. At `v = 1` the asymptotic value is
   0.2079, and a sweep over `[-10, 10]` gives 0.1880.
3. Limits: `P -> 1` for a sudden sweep; a slow sweep from the ground state follows it
   adiabatically.
4. Static bias: `P_flip(t) = delta^2 / W^2 sin^2(W t / 2)`, `W^2 = delta^2 + eps^2`.
5. Bounded minimum time for `eps0 = B >= delta` (Hegerfeldt 2013, in this
   notation): `+B` for `t1`, `0` for `t2`, `-B` for `t1`, with
   `t1 = 2 / sqrt(B^2 + delta^2) * arcsin(sqrt((B^2 + delta^2) / (4 B^2)))` and
   `t2 = (2 / delta) arctan((B^2 - delta^2) / (delta sqrt(3 B^2 - delta^2)))`.
   `B = 5` gives `T_min = 2.8730`. The unbounded limit is `2 arctan(eps0 / delta) / delta`.
6. Counterdiabatic term: exact only for continuous, unclipped control. A linear sweep plus the
   amplitude above reaches fidelity 1 for any `T`; the opposite sign gives 0.8283 at `T = 1`.
   The peak amplitude is `2 eps0 / (T delta)`, 10 at `T = 1`, above the default bound, so the
   check runs on the model with fine steps (2000) and no bound. At the task default (25 steps,
   midpoint samples, `T = 5`) the fidelity is 0.9999979; the check tolerance is above that.

### Validation gates (`validation/landau_zener.py`)

- Closed forms 1 to 6. Check 1 tests convergence with growing sweep range, since the finite-range
  error oscillates and is not monotonic.
- Dephasing at `delta = 0`, `eps = 0`, `initial_angle = pi/2`: coherence decays as
  `exp(-gamma_phi t)`, populations are constant.
- Trace, Hermiticity and positivity under random controls; Tsit5 against `Expm`.
- QuTiP cross-check of a random pulse, closed and dephased.
- Mutation tests: the sign of the counterdiabatic term, the factor 1/2 in either term, and swapped
  basis states must each break at least one check.
- The golden snapshot gains one entry; existing entries do not change.

Deliverables besides the code: `docs/models/landau_zener.md` and its nav entry, a CHANGELOG
entry, a review-log entry, registration in `validation.MODULES`, and tolerances that hold in
float32 (the finite-sweep check states its own, since Tsit5 at default tolerances is not
exact at `1e-6`).

Compatibility: additive, so a 0.3.x patch release under the current versioning rule.

## Out of scope

Relaxation, bias-dependent baths, multi-level or repeated crossings (Landau-Zener-Stueckelberg
interference), hardware units. Control lag belongs to phase 9.

## References

- Landau, Phys. Z. Sowjetunion 2, 46 (1932); Zener, Proc. R. Soc. A 137, 696 (1932)
- Vitanov and Garraway, Phys. Rev. A 53, 4288 (1996)
- Hegerfeldt, Phys. Rev. Lett. 111, 260501 (2013), arXiv:1305.6403
- Berry, J. Phys. A 42, 365303 (2009)
- Roland and Cerf, Phys. Rev. A 65, 042308 (2002)

## Implementation notes

- Exact finite-sweep reference (gate 2). No parabolic-cylinder routine for complex order is
  available without a new dependency (`scipy.special.pbdv` is real only, `mpmath` is not a core
  dependency). The Weber functions are entire, so their Maclaurin series is the Taylor series of
  the solution of `i dpsi/dt = H(t) psi`; `validation/landau_zener.py` sums it with `decimal`
  (120 digits) and forms `U(T, -T) = U(T, 0) U(-T, 0)^dagger`. It reproduces the designed
  values (0.187958 for `v = 1`, `[-10, 10]`).
- Gate 1 (`lz_asymptotic_probability`) reports the scaled envelope `max_L L |P_L - P_LZ|` for
  `L = 10, 20, 40` (tolerance 0.3, measured 0.199) instead of a monotone error, since the error
  oscillates; the unscaled errors (2.0e-2, 8.1e-3, 1.7e-3) are in the detail text.
- Gate 3 (limits) is one check, `lz_limits`: sudden sweep `v = 1000` from `|0>` and slow sweep
  `v = 0.2` from the ground state at `eps = -5`, the latter as the fidelity of the adiabatic
  state (the slow limit from a diabatic start only converges as the range grows).
- Gate 5 is split into `bounded_minimum_time` (fidelity of the bang-off-bang pulse, with a 10%
  shorter middle step that must fail) and `bounded_time_value` (`T_min = 2.8730`, above the
  unbounded limit). The pulse sign is `+B, 0, -B` as written in the design and reaches
  `F = 1`; the mirrored order reaches 0.8905.
- Gate 6 uses the env with `Expm`, 2000 steps and `action_bound = 1e3`; tolerance 2e-4 (float32
  error 7.2e-5, float64 6.7e-14). `bounded_minimum_time` has tolerance 1e-5 for the same reason
  (float32 5.4e-7).
- The validation module adds `task_reference` (reference `F >= 0.9997` on the default task and
  an idle control below 0.5) and splits the QuTiP check into a closed and a dephased check, and
  adds `observables` and `task_wiring` (below), so the module has 15 checks. The cross-checks use
  random bias and `sigma_y` controls.
- Additive public helpers in `qenvs.models.landau_zener`: `LandauZener.ground_state(epsilon)`,
  `bounded_pulse_times(delta, bound)` and `counterdiabatic_amplitude(delta, epsilon, rate)`; the
  closed forms live next to the model, as `stirap_pulses` does for the Lambda system. The model
  rejects a negative `delta` at construction.
- `ParameterSpec` unit string for `delta` is `"delta0"` (the reference gap).
- A mutation review found 17 of 44 single-edit mutants that passed the first 13 checks. The gaps
  and their fixes: the counterdiabatic and bounded-pulse checks ran only at `delta = 1`, so they
  also run at `delta = 0.6`, `eps0 = B = 3` (and the pulse at `B = delta = 1`, where `t2 = 0`);
  `T_min = 4.78834` there is pinned from a separate minimisation over `+B, 0, -B` durations with
  its own SU(2) propagator; `dephasing_decay` also starts from `|0>` and `|+y>`, which separates a
  `sigma_z` from a `sigma_x` or `sigma_y` jump operator; `observables` tests the four operators on
  the Bloch axes; `task_wiring` builds the task with non-default kwargs and tests the endpoints, a
  clipped rollout and the fallback reference policy.
  Rerun on the same 44 mutants, the checks fail for 42 in float64 and in float32; the other two
  (negative gap accepted, reference width of `delta`) fail a plain test.
- Mutation tests are in `tests/test_landau_zener.py` (24 mutants of the model, the closed
  forms, the task factory and the reference policy); each breaks at least one check in float64 and
  float32.
- Text corrections: the equation numbers of Hegerfeldt 2013 are dropped (not verified against the
  paper), and limit 3 is stated as adiabatic following from the ground state, which is what
  `lz_limits` tests.
- `F = 0.999750` of the reference policy is the ceiling of the `dt = 0.2` interval means (0.999985
  at `dt = 0.1`); only the continuous pulse reaches `F = 1`.
- The QuTiP checks test the solver and the plumbing, since the QuTiP Hamiltonian is written in the
  same convention; the analytic checks anchor the convention.
- Not done here: the review-log entry (left to the lead).
