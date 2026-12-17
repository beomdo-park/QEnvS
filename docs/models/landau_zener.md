# Landau-Zener control

Task id: `qubit/LandauZener-v0`. Model: `qenvs.models.LandauZener`. Environment:
`qenvs.envs.StateTransfer` (shared with `qubit/StateTransfer-v0`). Reference policy:
`qenvs.tasks.landau_zener.time_optimal_sweep`.

In `qubit/StateTransfer-v0` the control is the coupling $\sigma_x$ at fixed detuning. Here the
coupling is fixed and the control is the energy bias: the controller has to move through an
avoided crossing. The model has closed forms for the infinite sweep, for finite times and for
the bounded minimum time, so it is a strict test case for optimisers and for control-hardware
limits.

## Physics

Dimensionless, $\hbar = 1$, energies in units of the reference gap $\delta = 1$ and times in its
inverse:

$$
H(t) = \frac{\delta}{2}\,\sigma_x + \frac{\epsilon(t)}{2}\,\sigma_z ,
\qquad \sigma_z = \mathrm{diag}(1, -1).
$$

Index 0 is the lower diabatic state for $\epsilon < 0$ and index 1 for $\epsilon > 0$. The
eigenvalues are $\pm W/2$ with $W^2 = \delta^2 + \epsilon^2$ (minimum gap $\delta$ at
$\epsilon = 0$).

| field | meaning |
|---|---|
| `delta = 1.0` | minimum gap, $\ge 0$ (the task, its reference and $T_\mathrm{min}$ need $> 0$); randomisable on $[0, \infty)$, reference width 0.05 |
| `gamma_phi = 0.0` | pure dephasing in the diabatic basis, jump operator $\sqrt{\gamma_\phi/2}\,\sigma_z$ |
| `initial_angle = 0.0` | polar angle $a$ of the initial state $\cos(a/2)\,\lvert 0\rangle - \sin(a/2)\,\lvert 1\rangle$ |
| `y_control = False` | adds the second control operator $\sigma_y/2$ |

`initial_angle = arctan(delta / eps0)` is the ground state at $\epsilon = -\epsilon_0$; `0` is
the diabatic state of the textbook sweep. The angle is a stored number, not a function of the
current `delta`: under `ParameterRandomization` the endpoints stay those of the nominal device
and only the dynamics changes. `model.ground_state(eps)` returns the lower eigenstate at a
constant bias. Observables: `p1` and the Bloch components `sx`, `sy`, `sz`.

There is no relaxation in v0. A fixed jump operator $\lvert 0\rangle\langle 1\rvert$ is not
relaxation to the instantaneous ground state: it heats the system on one side of the crossing.
Bias-dependent rates need time-dependent jump operators and their own design.

## Task

From the ground state at $\epsilon = -\epsilon_0$ to the ground state at $\epsilon = +\epsilon_0$.
Reward per step = fidelity gain; the return is $F_\mathrm{final} - F_\mathrm{initial}$. Defaults:
`horizon=25`, `dt=0.2` ($T = 5$), `action_bound=5.0`, `delta=1.0`, `epsilon0=5.0`,
`gamma_phi=0.0`, `y_control=False`. The endpoint bias `epsilon0` may differ from `action_bound`.
The action is the bias (units of $\delta$); with `y_control=True` the second column is the
amplitude of $\sigma_y/2$.

**The duration is part of the physics.** With $\epsilon = 0$ the state rotates about $x$, and at
$T = \pi/\delta$ this maps the initial state exactly onto the target: an agent that outputs zero
scores 1. The default is therefore $T = 5$, where neither trivial policy works. Final fidelities
from a separate NumPy propagator ($\delta = 1$, $\epsilon_0 = B = 5$, initial fidelity 0.0385).
The local adiabatic sweep makes $\epsilon / (\delta^2 \sqrt{\delta^2 + \epsilon^2})$ linear in
time (Roland and Cerf 2002); it and the linear sweep are sampled at step midpoints, the
bang-off-bang column as interval means:

| $T$ | steps | zero action | linear sweep | local adiabatic sweep | bang-off-bang, then hold |
|---|---|---|---|---|---|
| 3 | 15 | 0.9952 | 0.3947 | 0.8988 | 0.999750 |
| 5 (default) | 25 | 0.3829 | 0.5338 | 0.9587 | 0.999750 |
| 10 | 50 | 0.9226 | 0.7866 | 0.9814 | 0.999750 |

Report the zero-action fidelity next to every result on this task.

**Reference policy.** The time-optimal pulse below, sampled as interval means, then
$\epsilon = +\epsilon_0$ (the target is stationary there). `reference(env)` receives only the
environment, so it reads $\epsilon_0 = \delta / \tan(\mathrm{initial\_angle})$ from the nominal
`env.model`. It needs $\delta > 0$, $\epsilon_0 = $ `action_bound` $\ge \delta$ and
$T \ge T_\mathrm{min}$; otherwise it returns the linear sweep. With `y_control=True` it returns
a second, zero column. On the default task it reaches $F = 0.999750$. This is the ceiling of the
`dt = 0.2` interval means of this pulse (0.999985 at `dt = 0.1`); only the continuous pulse
reaches $F = 1$.

## Closed forms

1. **Asymptotic Landau-Zener.** For $\epsilon = v t$ over an infinite range the probability of
   staying in the diabatic state is $P = \exp(-\pi \delta^2 / (2 v))$.
2. **Finite sweep.** The infinite-range formula does not describe a finite sweep, and the
   difference is not a solver error. At $v = 1$ the asymptotic value is 0.2079, and a sweep
   over $[-10, 10]$ gives 0.1880 (exact, parabolic cylinder functions of Vitanov and Garraway
   1996). The finite-range error oscillates with the range $L$ and is not monotone; its envelope
   falls as $1/L$, so the check bounds $L\,\lvert P_L - P_\mathrm{LZ}\rvert$.
3. **Limits.** $P \to 1$ for a sudden sweep. A slow sweep that starts in the ground state follows
   the instantaneous ground state adiabatically.
4. **Static bias** from $\lvert 0\rangle$: $P_\mathrm{flip}(t) = \delta^2/W^2 \sin^2(W t/2)$.
5. **Bounded minimum time** for $\epsilon_0 = B \ge \delta$ (Hegerfeldt 2013, in
   this notation): $+B$ for $t_1$, $0$ for $t_2$, $-B$ for $t_1$, with
   $t_1 = \frac{2}{\sqrt{B^2 + \delta^2}} \arcsin\sqrt{\frac{B^2 + \delta^2}{4 B^2}}$ and
   $t_2 = \frac{2}{\delta} \arctan\frac{B^2 - \delta^2}{\delta \sqrt{3 B^2 - \delta^2}}$.
   $B = 5$ gives $T_\mathrm{min} = 2.8730$. The unbounded limit is
   $2 \arctan(\epsilon_0/\delta)/\delta$.
6. **Counterdiabatic term.** Exact only for continuous, unclipped control. A linear sweep plus the
   amplitude $-\delta\,\epsilon'(t) / (\delta^2 + \epsilon^2)$ on the $\sigma_y/2$ control
   reaches fidelity 1 for any $T$; the opposite sign gives 0.8283 at $T = 1$. The peak amplitude
   is $2\epsilon_0/(T\delta)$, 10 at $T = 1$, above the default bound, so the check runs with fine
   steps (2000) and no bound. At the task default (25 steps, midpoint samples, $T = 5$) the
   fidelity is 0.9999979. Helper: `qenvs.models.landau_zener.counterdiabatic_amplitude`.

## Assumptions and validity

* Dimensionless two-level model; no hardware units (control lag belongs to a later phase).
* Pure dephasing only. Relaxation, bias-dependent baths, multi-level or repeated crossings
  (Landau-Zener-Stueckelberg interference) are out of scope.
* Closed forms 1 to 6 hold for the closed model. The bounded minimum time and the counterdiabatic
  term assume the sweep starts and ends in the stated ground states.

## Validation

All checks live in `qenvs.validation.landau_zener.CHECKS` and run in `tests/test_landau_zener.py`
and `qenvs validate`. Measured errors are from one run on CPU with dynamiqs 0.3.6, jax 0.7.2 and
QuTiP 5.3.1, once with x64 enabled and once in float32 (every check passes in both).
Sweeps use a time-dependent Hamiltonian and Tsit5 with `rtol=1e-7, atol=1e-9`. The exact
finite-sweep reference sums the Maclaurin series of the Weber functions in multiple precision
(`decimal`), which is the Taylor series of the solution of $i\dot\psi = H(t)\psi$.

| Check | Reference | Tolerance | Error (x64) | Error (float32) |
|---|---|---|---|---|
| `lz_asymptotic_probability` | $v = 1$: $\max_L L\,\lvert P_L - e^{-\pi\delta^2/2v}\rvert$ for $L = 10, 20, 40$ (errors 2.0e-2, 8.1e-3, 1.7e-3) | 0.3 | 0.199 | 0.199 |
| `lz_finite_sweep_exact` | $\epsilon = t$ over $[-10, 10]$: numeric vs exact $P = 0.187958$ | 1e-5 | 1.3e-7 | 7.0e-8 |
| `lz_limits` | $\max(1 - P_\mathrm{stay}, 1 - F_\mathrm{adiabatic})$: sudden $v = 1000$, slow $v = 0.2$ from the ground state at $\epsilon = -5$ | 5e-3 | 4.2e-4 | 4.2e-4 |
| `static_bias_rabi` | $\delta = 0.7$, $\epsilon = 1.1$: $P_1$ vs $\delta^2/W^2 \sin^2(Wt/2)$ over one period | 1e-6 | 8.7e-9 | 2.1e-7 |
| `bounded_minimum_time` | $\lvert 1 - F\rvert$ after $+B, 0, -B$ at $(\delta, B) = (1, 5), (0.6, 3), (1, 1)$; a 10% shorter middle step gives $1 - F = 0.015$ at the first two and must fail | 1e-5 | 2.2e-16 | 5.4e-7 |
| `bounded_time_value` | $T_\mathrm{min} = 2.87301$ vs 2.8730 at $(1, 5)$ and 4.78834 vs 4.78834 at $(0.6, 3)$, above the unbounded 2.74680 and 4.57800 | 1e-4 | 6.3e-6 | 6.3e-6 |
| `counterdiabatic_driving` | $(\delta, \epsilon_0) = (1, 5)$ at $T = 1, 5$ and $(0.6, 3)$ at $T = 1, 2$, 2000 steps, no bound: $\lvert 1 - F\rvert$ (opposite sign: $F = 0.8283$, 0.6394, 0.8435, 0.8180) | 2e-4 | 6.7e-14 | 7.2e-5 |
| `dephasing_decay` | $\delta = 0$, $\epsilon = 0$: from $\lvert -\rangle$ $\langle\sigma_x\rangle = -e^{-\gamma_\phi t}$, from $\lvert +y\rangle$ $\langle\sigma_y\rangle = e^{-\gamma_\phi t}$, $P_1 = 1/2$ in both; from $\lvert 0\rangle$ $P_1 = 0$ | 1e-6 | 3.1e-8 | 8.9e-8 |
| `density_matrix_constraints` | open, random bias and $\sigma_y$ controls, 15 steps: hermiticity, $\lvert\mathrm{tr}\rho - 1\rvert$, negativity | 1e-6 | 0 | 0 |
| `solver_convergence` | open random rollout: adaptive `Tsit5` vs exact `Expm`, $\max\lvert\Delta\rho\rvert$ | 1e-5 | 7.1e-7 | 9.0e-7 |
| `task_reference` | default task: $\max(0.9997 - F_\mathrm{reference}, 0)$, forced to 1 if the idle control scores above 0.5 ($F_\mathrm{reference} = 0.999750$, idle 0.3829) | 1e-6 | 0 | 0 |
| `observables` | `sx`, `sy`, `sz`, `p1` on the $\pm x$, $\pm y$, $\pm z$ eigenstates: $\pm 1$ on the matching axis, 0 off it, $P_1 = (1 - \langle\sigma_z\rangle)/2$ | 1e-6 | 2.2e-16 | 2.2e-16 |
| `task_wiring` | task built with `delta=0.6, epsilon0=3, horizon=10, dt=0.3, action_bound=4, y_control=True`: initial state and target vs eigenvectors, a clipped rollout vs the closed-form propagator ($1 - F$), the fallback reference vs the linear sweep | 1e-5 | 6.7e-16 | 2.5e-6 |
| `qutip_closed` | 10 random bias and $\sigma_y$ steps, `dt = 0.3`, $\delta = 0.8$: $\max\lvert\rho_\mathrm{qenvs} - \rho_\mathrm{qutip}\rvert$ vs QuTiP 5 `mesolve` | 1e-5 | 3.3e-8 | 2.5e-7 |
| `qutip_dephased` | same with $\gamma_\phi = 0.3$ | 1e-5 | 1.8e-8 | 1.9e-7 |

Without QuTiP the two cross-checks are reported as skipped. They test the solver
and the plumbing (actions, step order, operators): the QuTiP Hamiltonian is written in the same
convention as the model, so the convention itself is anchored by the analytic checks.

The reference 4.78834 (and 2.87301 again) comes from minimising $a + b + c$ over the pulses $+B$ for
$a$, $0$ for $b$, $-B$ for $c$ that transfer the state exactly, with an SU(2) propagator written
separately from QEnvS. It confirms the minimum within this pulse family; optimality over all
bounded controls is the result of Hegerfeldt.

Why these checks discriminate: `tests/test_landau_zener.py` applies 24 single-edit mutants
and requires each to break at least one check. They cover the signs, factors 1/2 and basis order of
the operators (caught by the sweep, bounded-pulse, counterdiabatic and QuTiP checks), the jump
operator (`dephasing_decay`, `qutip_dephased`), the observables (`observables`,
`dephasing_decay`), the $\delta$ factors of the closed forms, which $\delta = 1$ cannot see
(`counterdiabatic_driving`, `bounded_minimum_time`, `bounded_time_value`), and the forwarding of
the task kwargs and the fallback reference (`task_wiring`).

## References

- Landau, Phys. Z. Sowjetunion 2, 46 (1932); Zener, Proc. R. Soc. A 137, 696 (1932)
- Vitanov and Garraway, Phys. Rev. A 53, 4288 (1996)
- Hegerfeldt, Phys. Rev. Lett. 111, 260501 (2013), arXiv:1305.6403
- Berry, J. Phys. A 42, 365303 (2009)
- Roland and Cerf, Phys. Rev. A 65, 042308 (2002)
