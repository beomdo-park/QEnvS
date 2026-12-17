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
    """Growing sweep range: the error envelope against ``exp(-pi delta^2 / (2 v))`` is ``c / L``."""
    m = LandauZener()
    v, delta = 1.0, m.delta
    ref = _lz_probability(delta, v)
    # the finite-range error oscillates with L and is not monotone, so bound L |P - ref|
    ranges = (10.0, 20.0, 40.0)
    errs = [abs(_p_diabatic(_sweep_final_state(m, v, big_l)) - ref) for big_l in ranges]
    scaled = max(e * big_l for e, big_l in zip(errs, ranges, strict=True))
    detail = ", ".join(f"L={big_l:g}: {e:.1e}" for e, big_l in zip(errs, ranges, strict=True))
    return _res(
        "lz_asymptotic_probability",
        "analytic",
        scaled,
        0.3,
        f"max L |P - exp(-pi delta^2/2v)|, v={v:g} ({detail}); bounds the 1/L error envelope",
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
    """Hegerfeldt bang-off-bang pulse transfers the ground state with F = 1 at three (delta, B)."""
    infids, shorts = [], []
    # B = delta = 1 is the edge of the closed form (t2 = 0); delta = 0.6 tests the delta factors
    for delta, bound in ((1.0, 5.0), (0.6, 3.0), (1.0, 1.0)):
        t1, t2 = bounded_pulse_times(delta, bound)
        m = LandauZener(delta=delta, initial_angle=math.atan2(delta, bound))
        infids.append(abs(1.0 - _target_overlap(m, _bang_off_bang(m, bound, t1, t2), bound)))
        if t2 > 0:
            # necessity: a 10% shorter middle step must fail clearly (guards against a pulse
            # that reaches F = 1 for any t2)
            short = _bang_off_bang(m, bound, t1, 0.9 * t2)
            shorts.append(1.0 - _target_overlap(m, short, bound))
    return _res(
        "bounded_minimum_time",
        "analytic",
        max(infids) if min(shorts) > 1e-3 else 1.0,
        1e-5,
        "max |1 - F| after +B, 0, -B for (delta, B) = (1, 5), (0.6, 3), (1, 1): "
        + ", ".join(f"{x:.1e}" for x in infids)
        + "; 1 - F with a 10% shorter middle step (must exceed 1e-3): "
        + ", ".join(f"{x:.3f}" for x in shorts),
    )


def check_bounded_time_value() -> CheckResult:
    """``T_min = 2 t1 + t2``: 2.8730 at ``(delta, B) = (1, 5)``, 4.78834 at ``(0.6, 3)``.

    Both references come from minimising ``a + b + c`` over the pulses ``+B`` for ``a``, ``0``
    for ``b``, ``-B`` for ``c`` that transfer the ground state exactly, with an SU(2) propagator
    written separately from this package (SLSQP, 300 random starts): 2.873006 and 4.788344.
    ``T_min`` must also exceed the unbounded limit ``2 arctan(B / delta) / delta``.
    """
    errs, details, above = [], [], True
    for delta, bound, ref in ((1.0, 5.0, 2.8730), (0.6, 3.0, 4.78834)):
        t1, t2 = bounded_pulse_times(delta, bound)
        t_min = 2 * t1 + t2
        unbounded = 2.0 * math.atan(bound / delta) / delta
        above = above and t_min > unbounded
        errs.append(abs(t_min - ref))
        details.append(
            f"(delta, B) = ({delta:g}, {bound:g}): T_min = {t_min:.5f} vs {ref}, "
            f"unbounded {unbounded:.5f}"
        )
    return _res(
        "bounded_time_value",
        "analytic",
        max(errs) if above else 1.0,
        1e-4,
        "max |T_min - reference|, forced to 1 unless T_min exceeds the unbounded limit; "
        + "; ".join(details),
    )


def check_counterdiabatic_driving() -> CheckResult:
    """Linear sweep plus the counterdiabatic ``sigma_y/2`` amplitude reaches F = 1 for any T."""
    n = 2000
    tm = (np.arange(n) + 0.5) / n
    cases = ((1.0, 5.0, 1.0), (1.0, 5.0, 5.0), (0.6, 3.0, 1.0), (0.6, 3.0, 2.0))
    fids, opp = [], []
    for delta, eps0, total in cases:
        eps = -eps0 + 2 * eps0 * tm
        # fine steps, exact propagator and no bound: the term is exact for unclipped control
        env = _env(
            horizon=n,
            dt=total / n,
            action_bound=1e3,
            delta=delta,
            epsilon0=eps0,
            y_control=True,
            method=dq.method.Expm(),
        )
        cd = counterdiabatic_amplitude(delta, eps, 2 * eps0 / total)
        for sign, out in ((1.0, fids), (-1.0, opp)):
            actions = jnp.asarray(np.stack([eps, sign * cd], axis=1))
            out.append(float(env.info(env.rollout(actions)[0])["fidelity"]))
    labels = [f"(delta, eps0, T) = ({d:g}, {e:g}, {t:g})" for d, e, t in cases]
    return _res(
        "counterdiabatic_driving",
        "analytic",
        max(abs(1.0 - f) for f in fids) if max(opp) < 0.95 else 1.0,
        2e-4,
        f"max (1 - F) over {n} steps: "
        + ", ".join(f"{lab}: F = {f:.6f}" for lab, f in zip(labels, fids, strict=True))
        + "; the opposite sign gives F = "
        + ", ".join(f"{f:.4f}" for f in opp)
        + " (forced to 1 unless all below 0.95)",
    )


def check_dephasing_decay() -> CheckResult:
    """At ``delta = 0``, ``eps = 0``: coherences decay as ``exp(-gamma_phi t)``, populations stay.

    From ``|->`` (``initial_angle = pi/2``) ``<sx> = -exp(-gamma_phi t)``, from ``|+y>``
    ``<sy> = exp(-gamma_phi t)``, both with ``P1 = 1/2``; from ``|0>`` ``P1 = 0`` throughout. A
    ``sigma_x`` or ``sigma_y`` jump operator would move the populations of ``|0>``.
    """
    g = 0.4
    ts = jnp.linspace(0.0, 3.0, 7)
    decay = np.exp(-g * np.asarray(ts))
    m = LandauZener(delta=0.0, gamma_phi=g, initial_angle=math.pi / 2)
    plus_y = np.array([1.0, 1.0j]) / math.sqrt(2.0)
    rho_y = dq.asqarray(jnp.asarray(np.outer(plus_y, plus_y.conj())))
    starts = (
        (m.initial_state(), "sx", -decay, 0.5),
        (rho_y, "sy", decay, 0.5),
        (LandauZener(delta=0.0, gamma_phi=g).initial_state(), "sz", np.ones_like(decay), 0.0),
    )
    obs = m.observables()
    err = 0.0
    for rho0, name, coherence, p1_ref in starts:
        res = dq.mesolve(m.drift(), m.jump_ops(), rho0, ts, method=TIGHT, progress_meter=False)
        value = np.asarray(dq.expect(obs[name], res.states).real)
        p1 = np.asarray(dq.expect(obs["p1"], res.states).real)
        err = max(err, np.max(np.abs(value - coherence)), np.max(np.abs(p1 - p1_ref)))
    return _res(
        "dephasing_decay",
        "open_system",
        err,
        1e-6,
        "max deviation at delta = 0, eps = 0 from |->: <sx> = -exp(-gamma_phi t), P1 = 1/2; "
        "from |+y>: <sy> = exp(-gamma_phi t), P1 = 1/2; from |0>: <sz> = 1, P1 = 0",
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


def check_observables() -> CheckResult:
    """``sx``, ``sy``, ``sz``, ``p1`` on the six Bloch-axis states: +-1 on the matching axis."""
    r = 1.0 / math.sqrt(2.0)
    axes = {
        "sx": (np.array([r, r]), np.array([r, -r])),
        "sy": (np.array([r, 1j * r]), np.array([r, -1j * r])),
        "sz": (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
    }
    obs = {k: np.asarray(v.to_jax(), dtype=complex) for k, v in LandauZener().observables().items()}
    err = 0.0
    for axis, kets in axes.items():
        for sign, ket in zip((1.0, -1.0), kets, strict=True):
            for name in ("sx", "sy", "sz"):
                ref = sign if name == axis else 0.0
                err = max(err, abs(np.vdot(ket, obs[name] @ ket).real - ref))
            # P1 = (1 - <sz>) / 2: 0 on |0>, 1 on |1>, 1/2 on the equator
            p1_ref = (1.0 - sign) / 2.0 if axis == "sz" else 0.5
            err = max(err, abs(np.vdot(ket, obs["p1"] @ ket).real - p1_ref))
    return _res(
        "observables",
        "algebra",
        err,
        1e-6,
        "max |<O> - reference| for O = sx, sy, sz, p1 on the +-x, +-y, +-z eigenstates "
        "(+-1 on the matching axis, 0 off it, P1 = (1 - <sz>)/2)",
    )


def check_task_wiring() -> CheckResult:
    """Non-default task kwargs reach the model, the endpoints, the env and the reference policy.

    The initial state and the target must be the lowest eigenvectors at ``-epsilon0`` and
    ``+epsilon0`` of ``H`` written out here in NumPy from the kwargs. A rollout with both
    controls at twice the bound must equal ``exp(-i H T) psi_0`` with both controls at the bound
    (clipping, ``dt``, number of steps). With ``epsilon0 != action_bound`` the reference is the
    linear sweep at step midpoints, with a zero ``sigma_y`` column.
    """
    from qenvs.registry import registry

    delta, eps0, horizon, dt, bound = 0.6, 3.0, 10, 0.3, 4.0
    env = _env(
        delta=delta,
        epsilon0=eps0,
        horizon=horizon,
        dt=dt,
        action_bound=bound,
        y_control=True,
        method=dq.method.Expm(),
    )

    def eigh(eps: float, y: float = 0.0):
        return np.linalg.eigh(0.5 * np.array([[eps, delta - 1j * y], [delta + 1j * y, -eps]]))

    def infid(state: dq.QArray, ket: np.ndarray) -> float:
        psi = np.asarray(state.to_jax(), dtype=complex).reshape(-1)
        return abs(1.0 - abs(np.vdot(ket, psi)) ** 2)

    start, end = eigh(-eps0)[1][:, 0], eigh(eps0)[1][:, 0]
    errs = {
        "initial": infid(env.model.initial_state(), start),
        "target": infid(env.target, end),
    }
    fields = (env.horizon, env.dt, env.action_bound, env.action_dim)
    ref = np.asarray(registry["qubit/LandauZener-v0"].reference(env))
    wired = fields == (horizon, dt, bound, 2) and ref.shape == (horizon, 2)
    if wired:
        w, v = eigh(bound, bound)
        state, _ = env.rollout(jnp.full((horizon, 2), 2.0 * bound))
        final = v @ (np.exp(-1j * w * horizon * dt) * (v.conj().T @ start))
        errs["rollout"] = infid(state.qstate, final)
        sweep = eps0 * (2.0 * (np.arange(horizon) + 0.5) / horizon - 1.0)
        errs["reference"] = np.max(np.abs(ref - np.stack([sweep, 0.0 * sweep], axis=1)))
    return _res(
        "task_wiring",
        "control",
        max(errs.values()) if wired else 1.0,
        1e-5,
        f"delta={delta}, epsilon0={eps0:g}, horizon={horizon}, dt={dt}, action_bound={bound:g}, "
        "y_control: max of 1 - F (initial state, target, clipped rollout) and |reference - "
        "linear sweep|: "
        + ", ".join(f"{k} {e:.1e}" for k, e in errs.items())
        + f"; env (horizon, dt, action_bound, action_dim) = {fields}, forced to 1 if different",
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
    check_observables,
    check_task_wiring,
    check_qutip_closed,
    check_qutip_dephased,
)
