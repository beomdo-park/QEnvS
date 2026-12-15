"""Validation checks for the Landau-Zener model and task (``qubit/LandauZener-v0``).

Sweeps ``eps(t) = v t`` are integrated with a time-dependent Hamiltonian and a tight adaptive
Tsit5. The asymptotic Landau-Zener probability holds for an infinite sweep only, so the check
``lz_asymptotic_probability`` follows the error with growing sweep range and the finite-range
probability is compared with the exact solution (``lz_finite_sweep_exact``): the parabolic
cylinder (Weber) functions of Vitanov and Garraway (1996) are entire, so their Maclaurin series
is the Taylor series of the solution of ``i psi' = H(t) psi``. It is summed in multiple
precision with ``decimal`` (no new dependency), and the difference to the asymptotic value is
not a solver error. The QuTiP cross-checks need ``qutip`` (``qenvs[dev]`` extra); without it
they are reported as skipped.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal, localcontext

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np

from qenvs.models.landau_zener import (
    LandauZener,
    bounded_pulse_times,
    counterdiabatic_amplitude,
)
from qenvs.validation.core import CheckResult, skipped
from qenvs.validation.core import result as _result

MODEL = "LandauZener"
TIGHT = dq.method.Tsit5(rtol=1e-7, atol=1e-9)


def _res(name: str, category: str, error: float, tol: float, detail: str) -> CheckResult:
    return _result(name, category, error, tol, detail, model=MODEL)


# -------------------------------------------------------------------- helpers
def _sweep_final_state(model: LandauZener, v: float, half_range: float, method=TIGHT):
    """Final state of the linear sweep ``eps = v t`` from ``t = -L/v`` to ``L/v`` (``L`` = bias)."""
    h = model.drift() + dq.modulated(lambda t: v * t, model.controls()[0])
    t_end = half_range / v
    tsave = jnp.asarray([-t_end, t_end])
    res = dq.sesolve(h, model.initial_state(), tsave, method=method, progress_meter=False)
    return res.states[-1]


def _p_diabatic(state: dq.QArray) -> float:
    """Population of the diabatic state |0> (the one the sweep starts in)."""
    return float(jnp.abs(state.to_jax()[0, 0]) ** 2)


def _lz_probability(delta: float, v: float) -> float:
    """Asymptotic probability of staying in the diabatic state, ``exp(-pi delta^2 / (2 v))``."""
    return math.exp(-math.pi * delta**2 / (2.0 * v))


def _exact_sweep_probability(delta: float, v: float, half_range: float, digits: int = 120) -> float:
    """Exact diabatic survival probability of the sweep ``eps = v t`` over ``[-T, T]``.

    ``i d/dt (a, b) = [[v t / 2, delta / 2], [delta / 2, -v t / 2]] (a, b)`` has the entire
    solution ``sum_n c_n t^n`` with ``(n + 1) a_{n+1} = -i (v a_{n-1} + delta b_n) / 2`` and
    ``(n + 1) b_{n+1} = -i (-v b_{n-1} + delta a_n) / 2``. ``U(T, -T) = U(T, 0) U(-T, 0)^dagger``
    and the answer is ``|U[0, 0]|^2`` for the start in |0>.
    """
    t_end = half_range / v
    with localcontext() as ctx:
        ctx.prec = digits
        d, vv, tt = Decimal(delta) / 2, Decimal(v) / 2, Decimal(t_end)

        def cmul_mi(z):  # -i z, z = (re, im)
            return (z[1], -z[0])

        def series(t: Decimal, col: int):
            """Solution at ``t`` with the initial vector e_col, as ((a_re, a_im), (b_re, b_im))."""
            zero = (Decimal(0), Decimal(0))
            a = [(Decimal(1 - col), Decimal(0))]
            b = [(Decimal(col), Decimal(0))]
            am1, bm1 = zero, zero
            tot_a, tot_b = [a[0][0], a[0][1]], [b[0][0], b[0][1]]
            tn = Decimal(1)
            n = 0
            small = 0
            while small < 5 and n < 20000:
                an, bn = a[-1], b[-1]
                ra = cmul_mi((vv * am1[0] + d * bn[0], vv * am1[1] + d * bn[1]))
                rb = cmul_mi((-vv * bm1[0] + d * an[0], -vv * bm1[1] + d * an[1]))
                na = (ra[0] / (n + 1), ra[1] / (n + 1))
                nb = (rb[0] / (n + 1), rb[1] / (n + 1))
                am1, bm1 = an, bn
                a.append(na)
                b.append(nb)
                tn = tn * t
                n += 1
                da = (na[0] * tn, na[1] * tn)
                db = (nb[0] * tn, nb[1] * tn)
                tot_a[0] += da[0]
                tot_a[1] += da[1]
                tot_b[0] += db[0]
                tot_b[1] += db[1]
                size = max(abs(da[0]), abs(da[1]), abs(db[0]), abs(db[1]))
                small = small + 1 if size < Decimal(10) ** (-(digits // 2)) else 0
            return tuple(tot_a), tuple(tot_b)

        # U(t, 0): columns are the solutions from e_0 and e_1
        def u_matrix(t: Decimal):
            c0 = series(t, 0)
            c1 = series(t, 1)
            return [[c0[0], c1[0]], [c0[1], c1[1]]]

        up, um = u_matrix(tt), u_matrix(-tt)
        # element (0, 0) of U(T,0) U(-T,0)^dagger = sum_k up[0][k] conj(um[0][k])
        re = Decimal(0)
        im = Decimal(0)
        for k in range(2):
            x, y = up[0][k], um[0][k]
            re += x[0] * y[0] + x[1] * y[1]
            im += x[1] * y[0] - x[0] * y[1]
        return float(re * re + im * im)


def _target_overlap(model: LandauZener, state: dq.QArray, epsilon: float) -> float:
    """Fidelity of ``state`` with the ground state at the constant bias ``epsilon``."""
    t = model.ground_state(epsilon).to_jax()
    rho = state.todm().to_jax()
    return float(jnp.real(jnp.conj(t).T @ rho @ t)[0, 0])


def _env(**kw):
    from qenvs.registry import make

    return make("qubit/LandauZener-v0", **kw)


# --------------------------------------------------------------------- checks
def check_lz_asymptotic_probability() -> CheckResult:
    """Linear sweep over a growing range converges to ``exp(-pi delta^2 / (2 v))`` as ``1/L``."""
    m = LandauZener()
    v, delta = 1.0, m.delta
    ref = _lz_probability(delta, v)
    # the finite-range error oscillates with the range, so compare the envelope c(L) = L |P - ref|
    ranges = (10.0, 20.0, 40.0)
    errs = [abs(_p_diabatic(_sweep_final_state(m, v, big_l)) - ref) for big_l in ranges]
    scaled = max(e * big_l for e, big_l in zip(errs, ranges, strict=True))
    detail = ", ".join(f"L={big_l:g}: {e:.1e}" for e, big_l in zip(errs, ranges, strict=True))
    return _res(
        "lz_asymptotic_probability",
        "analytic",
        scaled,
        0.3,
        f"max L |P - exp(-pi delta^2/2v)|, v={v:g} ({detail}); the error falls as 1/L",
    )


def check_lz_finite_sweep_exact() -> CheckResult:
    """Finite sweep ``[-10, 10]`` against the exact (parabolic cylinder) solution."""
    m = LandauZener()
    v, big_l = 1.0, 10.0
    exact = _exact_sweep_probability(m.delta, v, big_l)
    num = _p_diabatic(_sweep_final_state(m, v, big_l))
    asym = _lz_probability(m.delta, v)
    return _res(
        "lz_finite_sweep_exact",
        "analytic",
        num - exact,
        1e-5,
        f"|P_numeric - P_exact| for eps = t over [-{big_l:g}, {big_l:g}]: exact {exact:.6f}, "
        f"asymptotic {asym:.6f} (the {abs(exact - asym):.1e} gap is the finite range, "
        "not a solver error)",
    )


def check_lz_limits() -> CheckResult:
    """Sudden sweep keeps the diabatic state, slow sweep from the ground state stays adiabatic."""
    m = LandauZener()
    sudden = _p_diabatic(_sweep_final_state(m, 1000.0, 10.0))
    slow_model = LandauZener(initial_angle=math.atan2(m.delta, 5.0))
    final = _sweep_final_state(slow_model, 0.2, 5.0)
    slow_flip = 1.0 - _target_overlap(slow_model, final, 5.0)
    err = max(1.0 - sudden, slow_flip)
    return _res(
        "lz_limits",
        "analytic",
        err,
        5e-3,
        f"max(1 - P_stay, 1 - F_adiabatic): sudden v=1000 (P_stay {sudden:.5f}), slow v=0.2 "
        f"from the ground state at eps = -5 (1 - F {slow_flip:.1e})",
    )


def check_static_bias_rabi() -> CheckResult:
    """Constant bias from |0>: ``P_flip(t) = delta^2 / W^2 sin^2(W t / 2)``."""
    delta, eps = 0.7, 1.1
    m = LandauZener(delta=delta)
    w = math.hypot(delta, eps)
    ts = jnp.linspace(0.0, 2 * jnp.pi / w, 17)
    res = dq.sesolve(
        m.hamiltonian(jnp.array([eps])), m.initial_state(), ts, method=TIGHT, progress_meter=False
    )
    p1 = np.asarray(dq.expect(m.observables()["p1"], res.states).real)
    ref = delta**2 / w**2 * np.sin(w * np.asarray(ts) / 2) ** 2
    return _res(
        "static_bias_rabi",
        "analytic",
        np.max(np.abs(p1 - ref)),
        1e-6,
        f"max |P1 - delta^2/W^2 sin^2(Wt/2)| over one period, delta={delta}, eps={eps}",
    )


def _bang_off_bang(model: LandauZener, bound: float, t1: float, t2: float) -> dq.QArray:
    """Exact (matrix exponential) evolution under ``+B`` for t1, ``0`` for t2, ``-B`` for t1."""
    psi = model.initial_state()
    for eps, dur in ((bound, t1), (0.0, t2), (-bound, t1)):
        psi = model.evolve(psi, model.hamiltonian(jnp.array([eps])), dur, method=dq.method.Expm())
    return psi


def check_bounded_minimum_time() -> CheckResult:
    """Hegerfeldt bang-off-bang pulse (B = 5) transfers the ground state with F = 1."""
    bound = 5.0
    t1, t2 = bounded_pulse_times(1.0, bound)
    m = LandauZener(initial_angle=math.atan2(1.0, bound))
    infid = 1.0 - _target_overlap(m, _bang_off_bang(m, bound, t1, t2), bound)
    # necessity: a 10% shorter middle step must fail clearly (guards against a pulse that
    # reaches F = 1 for any t2)
    infid_short = 1.0 - _target_overlap(m, _bang_off_bang(m, bound, t1, 0.9 * t2), bound)
    return _res(
        "bounded_minimum_time",
        "analytic",
        infid if infid_short > 1e-3 else 1.0,
        1e-5,
        f"1 - F after +B, 0, -B for t1 = {t1:.4f}, t2 = {t2:.4f}, B = {bound:g}; "
        f"1 - F with a 10% shorter middle step: {infid_short:.3f}",
    )


def check_bounded_time_value() -> CheckResult:
    """``T_min = 2 t1 + t2 = 2.8730`` for ``delta = 1``, ``B = 5``, above the unbounded limit."""
    t1, t2 = bounded_pulse_times(1.0, 5.0)
    t_min = 2 * t1 + t2
    unbounded = 2.0 * math.atan(5.0)
    return _res(
        "bounded_time_value",
        "analytic",
        t_min - 2.8730 if t_min > unbounded else 1.0,
        1e-4,
        f"|T_min - 2.8730| with T_min = {t_min:.5f} (unbounded limit {unbounded:.5f}, "
        "which T_min must exceed)",
    )


def check_counterdiabatic_driving() -> CheckResult:
    """Linear sweep plus the counterdiabatic ``sigma_y/2`` amplitude reaches F = 1 for any T."""
    delta, eps0, n = 1.0, 5.0, 2000
    tm = (np.arange(n) + 0.5) / n
    eps = -eps0 + 2 * eps0 * tm
    fids, opp = [], []
    for total in (1.0, 5.0):
        # fine steps, exact propagator and no bound: the term is exact for unclipped control
        env = _env(
            horizon=n, dt=total / n, action_bound=1e3, y_control=True, method=dq.method.Expm()
        )
        cd = counterdiabatic_amplitude(delta, eps, 2 * eps0 / total)
        for sign, out in ((1.0, fids), (-1.0, opp)):
            actions = jnp.asarray(np.stack([eps, sign * cd], axis=1))
            out.append(float(env.info(env.rollout(actions)[0])["fidelity"]))
    return _res(
        "counterdiabatic_driving",
        "analytic",
        max(abs(1.0 - f) for f in fids) if min(opp) < 0.95 else 1.0,
        2e-4,
        f"max (1 - F) for T = 1 and 5 over {n} steps: F = {fids[0]:.6f}, {fids[1]:.6f}; "
        f"the opposite sign gives F = {opp[0]:.4f}, {opp[1]:.4f} (forced to 1 unless below 0.95)",
    )


def check_dephasing_decay() -> CheckResult:
    """At ``delta = 0``, ``eps = 0``, ``initial_angle = pi/2``: ``<sx> = -exp(-gamma_phi t)``."""
    g = 0.4
    m = LandauZener(delta=0.0, gamma_phi=g, initial_angle=math.pi / 2)
    ts = jnp.linspace(0.0, 3.0, 7)
    res = dq.mesolve(
        m.drift(), m.jump_ops(), m.initial_state(), ts, method=TIGHT, progress_meter=False
    )
    obs = m.observables()
    sx = np.asarray(dq.expect(obs["sx"], res.states).real)
    p1 = np.asarray(dq.expect(obs["p1"], res.states).real)
    err = max(np.max(np.abs(sx + np.exp(-g * np.asarray(ts)))), np.max(np.abs(p1 - 0.5)))
    return _res(
        "dephasing_decay",
        "open_system",
        err,
        1e-6,
        "max(|<sx> + exp(-gamma_phi t)|, |P1 - 1/2|) at delta = 0, eps = 0",
    )


def check_density_matrix_constraints() -> CheckResult:
    """Open task under random bias and sigma_y control: rho stays Hermitian, trace-1, PSD."""
    env = _env(horizon=15, dt=0.3, gamma_phi=0.2, y_control=True)
    key = jax.random.PRNGKey(7)
    actions = jax.random.uniform(key, (15, env.action_dim), minval=-5.0, maxval=5.0)
    state, _ = env.rollout(actions)
    rho = np.asarray(state.qstate.to_jax())
    herm = np.max(np.abs(rho - rho.conj().T))
    tr = abs(np.trace(rho).real - 1.0)
    neg = max(0.0, -float(np.min(np.linalg.eigvalsh(rho))))
    return _res(
        "density_matrix_constraints",
        "constraints",
        max(herm, tr, neg),
        1e-6,
        f"hermiticity={herm:.2e}, |tr-1|={tr:.2e}, negativity={neg:.2e}",
    )


def check_solver_convergence() -> CheckResult:
    """Adaptive Tsit5 vs exact matrix exponential on an open random rollout."""
    kw = {"horizon": 12, "dt": 0.25, "gamma_phi": 0.1, "y_control": True}
    actions = jax.random.uniform(jax.random.PRNGKey(3), (12, 2), minval=-5.0, maxval=5.0)
    sa, _ = _env(method=dq.method.Tsit5(), **kw).rollout(actions)
    sb, _ = _env(method=dq.method.Expm(), **kw).rollout(actions)
    err = np.max(np.abs(np.asarray(sa.qstate.to_jax()) - np.asarray(sb.qstate.to_jax())))
    return _res(
        "solver_convergence", "numerics", err, 1e-5, "max |rho_Tsit5 - rho_Expm| at episode end"
    )


def check_task_reference() -> CheckResult:
    """Default task: reference pulse reaches F >= 0.9997, while the idle control does not."""
    from qenvs.registry import registry

    env = _env()
    ref = registry["qubit/LandauZener-v0"].reference(env)
    f_ref = float(env.info(env.rollout(jnp.asarray(ref))[0])["fidelity"])
    f_zero = float(env.info(env.rollout(jnp.zeros((env.horizon, 1)))[0])["fidelity"])
    return _res(
        "task_reference",
        "control",
        max(0.9997 - f_ref, 0.0) if f_zero < 0.5 else 1.0,
        1e-6,
        f"max(0.9997 - F_reference, 0), forced to 1 if the idle control scores above 0.5: "
        f"F_reference = {f_ref:.6f}, F_zero_action = {f_zero:.4f}",
    )


def _qutip_cross_check(name: str, gamma_phi: float) -> CheckResult:
    """Random piecewise-constant bias and sigma_y control: env rollout vs QuTiP 5 ``mesolve``."""
    try:
        import qutip as qt
    except ImportError:
        return skipped(
            name, "cross_check", 1e-5, "not run: qutip is not installed (qenvs[dev])", model=MODEL
        )
    horizon, dt, bound, delta = 10, 0.3, 5.0, 0.8
    env = _env(
        horizon=horizon, dt=dt, delta=delta, gamma_phi=gamma_phi, y_control=True, method=TIGHT
    )
    actions = jax.random.uniform(jax.random.PRNGKey(5), (horizon, 2), minval=-bound, maxval=bound)
    state, _ = env.rollout(actions)
    rho_dq = np.asarray(state.qstate.todm().to_jax())
    # the env casts actions to float32; feed QuTiP the identical amplitudes
    amps = np.asarray(jnp.asarray(actions, dtype=jnp.float32), dtype=np.float64)
    amps = np.clip(amps, -bound, bound)
    angle = float(env.model.initial_angle)
    psi = np.array([np.cos(angle / 2), -np.sin(angle / 2)])
    rho = qt.Qobj(np.outer(psi, psi))
    c_ops = [np.sqrt(gamma_phi / 2) * qt.sigmaz()] if gamma_phi > 0 else []
    opts = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100_000, "progress_bar": ""}
    # qutip.sigmaz() = diag(1, -1): index 0 is the lower diabatic state, as here
    for ex, ey in amps:
        h = (
            0.5 * delta * qt.sigmax()
            + 0.5 * float(ex) * qt.sigmaz()
            + 0.5 * float(ey) * qt.sigmay()
        )
        rho = qt.mesolve(h, rho, [0.0, dt], c_ops=c_ops, options=opts).states[-1]
    err = float(np.max(np.abs(rho_dq - rho.full())))
    kind = "dephased" if gamma_phi > 0 else "closed"
    return _res(
        name,
        "cross_check",
        err,
        1e-5,
        f"max |rho_dynamiqs - rho_qutip| after {horizon} random steps, {kind}, delta={delta}, "
        f"gamma_phi={gamma_phi} (qutip {qt.__version__})",
    )


def check_qutip_closed() -> CheckResult:
    """Closed random bias and sigma_y pulse: match QuTiP 5 to 1e-5."""
    return _qutip_cross_check("qutip_closed", 0.0)


def check_qutip_dephased() -> CheckResult:
    """Dephased random bias and sigma_y pulse: match QuTiP 5 to 1e-5."""
    return _qutip_cross_check("qutip_dephased", 0.3)


CHECKS: tuple[Callable[[], CheckResult], ...] = (
    check_lz_asymptotic_probability,
    check_lz_finite_sweep_exact,
    check_lz_limits,
    check_static_bias_rabi,
    check_bounded_minimum_time,
    check_bounded_time_value,
    check_counterdiabatic_driving,
    check_dephasing_decay,
    check_density_matrix_constraints,
    check_solver_convergence,
    check_task_reference,
    check_qutip_closed,
    check_qutip_dephased,
)
