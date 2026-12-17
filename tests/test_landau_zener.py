"""LandauZener model, its physics checks and task API (qubit/LandauZener-v0)."""

import dataclasses
import math

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qenvs
from qenvs.distributions import TruncatedNormal
from qenvs.models import LandauZener
from qenvs.models import landau_zener as model_module
from qenvs.models.landau_zener import bounded_pulse_times, counterdiabatic_amplitude
from qenvs.tasks import landau_zener as task_module
from qenvs.validation import landau_zener as validation
from qenvs.wrappers.randomization import ParameterRandomization

ID = "qubit/LandauZener-v0"


# ------------------------------------------------------------- physics checks
@pytest.mark.parametrize("check", validation.CHECKS, ids=lambda c: c.__name__)
def test_physics_check_passes(check):
    r = check()
    assert r.model == "LandauZener"
    assert r.passed or r.skipped, f"{r.name}: error={r.error:.3e} > tol={r.tolerance:.0e}"


def test_exact_sweep_reference_values():
    # delta = 1, v = 1 over [-10, 10]: 0.1880 (the asymptotic value is 0.2079)
    assert validation._exact_sweep_probability(1.0, 1.0, 10.0) == pytest.approx(0.187958, abs=2e-6)
    # no coupling: the state never leaves |0>
    assert validation._exact_sweep_probability(0.0, 1.0, 10.0) == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------ model API
def test_hamiltonian_and_dimensions():
    m = LandauZener(delta=0.6, y_control=True)
    assert m.dim == 2 and m.n_controls == 2 and not m.is_open
    h = np.asarray(m.hamiltonian(jnp.array([1.3, 0.4])).to_jax())
    sx, sy, sz = (
        np.array(a, dtype=complex)
        for a in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1.0, -1.0]))
    )
    np.testing.assert_allclose(h, 0.3 * sx + 0.65 * sz + 0.2 * sy, atol=1e-6)
    assert LandauZener().n_controls == 1
    assert LandauZener(gamma_phi=0.1).is_open


def test_initial_state_angle_and_ground_state():
    assert LandauZener().initial_state().isket()
    assert LandauZener(gamma_phi=0.1).initial_state().isdm()
    psi = np.asarray(LandauZener(initial_angle=0.0).initial_state().to_jax())[:, 0]
    np.testing.assert_allclose(psi, [1.0, 0.0], atol=1e-7)
    m = LandauZener(delta=0.8)
    for eps in (-5.0, -0.3, 0.0, 0.7, 5.0):
        h = np.asarray(m.hamiltonian(jnp.array([eps])).to_jax())
        _, v = np.linalg.eigh(h)
        ground = np.asarray(m.ground_state(eps).to_jax())[:, 0]
        assert abs(np.vdot(v[:, 0], ground)) ** 2 == pytest.approx(1.0, abs=1e-6)
    # initial_angle = arctan(delta / eps0) is the ground state at eps = -eps0
    m = LandauZener(delta=1.0, initial_angle=math.atan2(1.0, 5.0))
    f = float(dq.fidelity(m.initial_state(), m.ground_state(-5.0)))
    assert f == pytest.approx(1.0, abs=1e-6)


def test_dephasing_jump_operator_and_observables():
    m = LandauZener(gamma_phi=0.5)
    (op,) = m.jump_ops()
    np.testing.assert_allclose(
        np.asarray(op.to_jax()), math.sqrt(0.25) * np.diag([1.0, -1.0]), atol=1e-6
    )
    assert set(m.observables()) == {"p1", "sx", "sy", "sz"}


def test_negative_gap_is_rejected():
    with pytest.raises(ValueError, match="delta"):
        LandauZener(delta=-0.1)


def test_randomisable_parameters():
    m = LandauZener()
    assert set(m.parameter_specs()) == {"delta"}
    assert m.parameter_specs()["delta"].support == (0.0, math.inf)
    assert m.parameter_specs()["delta"].w_ref == 0.05
    m.check_parameters(delta=0.0)
    with pytest.raises(ValueError, match="support"):
        m.check_parameters(delta=-0.1)
    for name in ("gamma_phi", "initial_angle", "y_control"):
        with pytest.raises(ValueError, match=name):
            m.with_parameters(**{name: 0.1})
    # randomisation changes the dynamics, not the endpoints of the nominal device
    dist = TruncatedNormal(std=0.05, low=-0.2, high=0.2)
    env = ParameterRandomization(qenvs.make(ID), {"delta": dist})
    state, _ = env.reset(jax.random.PRNGKey(0))
    episode = env.episode_model(state)
    assert float(episode.delta) != 1.0
    assert float(episode.initial_angle) == pytest.approx(math.atan2(1.0, 5.0))


# ------------------------------------------------------------------- task API
def test_task_registry_metadata():
    spec = qenvs.registry[ID]
    assert spec.model == "qenvs.models.LandauZener"
    assert spec.references and spec.reference is not None
    assert spec.units["control"].startswith("bias eps")
    assert "delta" in spec.units["energy"]
    assert set(spec.kwargs) >= {"delta", "epsilon0", "gamma_phi", "y_control"}


def test_default_task_and_kwargs():
    env = qenvs.make(ID)
    assert (env.horizon, env.dt, env.action_bound, env.action_dim) == (25, 0.2, 5.0, 1)
    assert not env.model.is_open
    assert float(env.model.initial_angle) == pytest.approx(math.atan2(1.0, 5.0))
    env2 = qenvs.make(ID, y_control=True, gamma_phi=0.1, delta=0.5, epsilon0=3.0, horizon=10)
    assert env2.action_dim == 2 and env2.model.is_open and env2.horizon == 10
    assert float(env2.model.initial_angle) == pytest.approx(math.atan2(0.5, 3.0))


def _final_fidelity(env, actions):
    state, _ = env.rollout(jnp.asarray(actions))
    return float(env.info(state)["fidelity"])


def test_duration_is_part_of_the_physics():
    env = qenvs.make(ID)
    assert _final_fidelity(env, np.zeros((25, 1))) == pytest.approx(0.3829, abs=1e-3)
    # at T = pi / delta an idle control already transfers the state
    long = qenvs.make(ID, horizon=10, dt=math.pi / 10)
    assert _final_fidelity(long, np.zeros((10, 1))) > 0.99


def test_reference_policy_default_and_fallbacks():
    env = qenvs.make(ID)
    ref = np.asarray(qenvs.registry[ID].reference(env))
    assert ref.shape == (25, 1)
    assert _final_fidelity(env, ref) >= 0.9997
    assert np.all(np.abs(ref) <= env.action_bound + 1e-12)
    # y_control adds a zero column
    env_y = qenvs.make(ID, y_control=True)
    ref_y = np.asarray(qenvs.registry[ID].reference(env_y))
    assert ref_y.shape == (25, 2) and not ref_y[:, 1].any()
    assert _final_fidelity(env_y, ref_y) >= 0.9997
    # T < T_min, delta = 0, or epsilon0 != action_bound: linear sweep from -eps0 to +eps0
    for kw in ({"horizon": 10}, {"delta": 0.0}, {"epsilon0": 3.0}):
        e = qenvs.make(ID, **kw)
        r = np.asarray(qenvs.registry[ID].reference(e))[:, 0]
        eps0 = 5.0 if "epsilon0" not in kw else 3.0
        mid = (np.arange(e.horizon) + 0.5) / e.horizon
        np.testing.assert_allclose(r, eps0 * (-1 + 2 * mid), atol=1e-12)


def test_reference_works_in_float32_and_gradients_flow():
    env = qenvs.make(ID)
    ref = jnp.asarray(qenvs.registry[ID].reference(env), dtype=jnp.float32)
    g = jax.grad(lambda a: env.rollout(a)[1].sum())(ref)
    assert g.shape == ref.shape and bool(jnp.all(jnp.isfinite(g)))


def test_closed_forms():
    t1, t2 = bounded_pulse_times(1.0, 5.0)
    assert 2 * t1 + t2 == pytest.approx(2.8730, abs=5e-5)
    with pytest.raises(ValueError, match="bounded pulse"):
        bounded_pulse_times(2.0, 1.0)
    # B = delta is allowed and has no middle step; the pulse +B, -B then transfers exactly
    t1, t2 = bounded_pulse_times(1.0, 1.0)
    assert t2 == 0.0
    m = LandauZener(initial_angle=math.atan2(1.0, 1.0))
    final = validation._bang_off_bang(m, 1.0, t1, t2)
    assert validation._target_overlap(m, final, 1.0) == pytest.approx(1.0, abs=1e-6)
    assert counterdiabatic_amplitude(1.0, 0.0, 10.0) == pytest.approx(-10.0)


# ------------------------------------------------------------- mutation tests
def _broken_checks(checks=validation.CHECKS):
    """Names of the checks that fail (or raise) under the current, possibly mutated, code."""
    broken = []
    for check in checks:
        name = check.__name__.removeprefix("check_")
        try:
            r = check()
        except Exception:  # a mutant may break a check by raising
            broken.append(name)
            continue
        if not r.passed and not r.skipped:
            broken.append(name)
    return broken


def _controls(bias, y):
    """Mutant control list: ``bias`` always, ``y`` only when the model has ``y_control``."""
    return lambda self: [bias, *([y] if self.y_control else [])]


def _swapped_initial_state(self):
    ket = jnp.cos(self.initial_angle / 2) * dq.basis(2, 1) - jnp.sin(
        self.initial_angle / 2
    ) * dq.basis(2, 0)
    return ket.todm() if self.is_open else ket


def _jump(rate_factor, op):
    """Mutant jump operators: ``sqrt(rate_factor gamma_phi) op``, none for the closed model."""
    return lambda self: [jnp.sqrt(rate_factor * self.gamma_phi) * op] if self.gamma_phi > 0 else []


def _observables(**edit):
    """Mutant observables: the correct operators with the given entries replaced."""
    right = {"p1": dq.basis(2, 1).todm(), "sx": dq.sigmax(), "sy": dq.sigmay(), "sz": dq.sigmaz()}
    return lambda self: {**right, **edit}


def _model(method, impl):
    """Mutant that replaces a method of the model class."""
    return lambda mp: mp.setattr(LandauZener, method, impl)


def _function(name, impl):
    """Mutant of a module-level closed form, replaced wherever it is imported."""

    def apply(mp):
        for module in (model_module, validation, task_module):
            if hasattr(module, name):
                mp.setattr(module, name, impl)

    return apply


def _factory(edit):
    """Mutant of the task factory: ``edit(kw)`` rewrites the kwargs, or returns a function that
    rewrites the built env given ``epsilon0``."""

    def factory(**kw):
        eps0 = float(kw.get("epsilon0", 5.0))
        post = edit(kw)
        env = task_module._landau_zener(**kw)
        return post(env, eps0) if post else env

    return lambda mp: mp.setitem(
        qenvs.registry, ID, dataclasses.replace(qenvs.registry[ID], factory=factory)
    )


def _drop(name):
    """Factory edit: the kwarg ``name`` never reaches the factory."""

    def edit(kw):
        kw.pop(name, None)

    return edit


def _replace(fn):
    """Factory edit: ``fn(env, epsilon0)`` rewrites the built env."""
    return lambda kw: fn


def _reference(policy):
    """Mutant that replaces the reference policy of the task."""
    return lambda mp: mp.setitem(
        qenvs.registry, ID, dataclasses.replace(qenvs.registry[ID], reference=policy)
    )


def _left_sampled_sweep(env):
    """``time_optimal_sweep`` whose fallback sweep is sampled at step starts, not midpoints."""
    ref = task_module.time_optimal_sweep(env)
    eps0 = float(env.model.delta) / math.tan(float(env.model.initial_angle))
    if math.isclose(eps0, env.action_bound, rel_tol=1e-6):
        return ref  # the time-optimal pulse, not the fallback
    return ref.at[:, 0].add(-eps0 / env.horizon)


def _pulse_times(asin_arg, atan_arg):
    """``bounded_pulse_times`` with mutated arcsin and arctan arguments."""

    def times(delta, bound):
        if not 0.0 < delta <= bound:
            raise ValueError("the bounded pulse needs 0 < delta <= bound")
        w = math.sqrt(bound**2 + delta**2)
        t1 = 2.0 / w * math.asin(math.sqrt(asin_arg(delta, bound, w)))
        t2 = (2.0 / delta) * math.atan(atan_arg(delta, bound))
        return t1, t2

    return times


def _strict_guard(delta, bound):
    if not 0.0 < delta < bound:
        raise ValueError("the bounded pulse needs 0 < delta < bound")
    return bounded_pulse_times(delta, bound)


def _asin_arg(d, b, w):
    return w**2 / (4.0 * b**2)


def _atan_arg(d, b):
    return (b**2 - d**2) / (d * math.sqrt(3 * b**2 - d**2))


_HALF_SZ, _HALF_SY = 0.5 * dq.sigmaz(), 0.5 * dq.sigmay()

MUTANTS = {
    # model operators and initial state
    "counterdiabatic_sign": _model("controls", _controls(_HALF_SZ, -_HALF_SY)),
    "missing_half_gap": _model("drift", lambda self: self.delta * dq.sigmax()),
    "missing_half_bias": _model("controls", _controls(dq.sigmaz(), _HALF_SY)),
    "missing_half_counterdiabatic": _model("controls", _controls(_HALF_SZ, dq.sigmay())),
    "swapped_bias_sign": _model("controls", _controls(-_HALF_SZ, _HALF_SY)),
    "swapped_initial_state": _model("initial_state", _swapped_initial_state),
    # dephasing operator
    "jump_sigma_y": _model("jump_ops", _jump(0.5, dq.sigmay())),
    "jump_rate_doubled": _model("jump_ops", _jump(1.0, dq.sigmaz())),
    # observables
    "sy_is_sigma_x": _model("observables", _observables(sy=dq.sigmax())),
    "sz_flipped": _model("observables", _observables(sz=-dq.sigmaz())),
    # closed forms whose delta dependence is invisible at delta = 1
    "counterdiabatic_without_delta": _function(
        "counterdiabatic_amplitude", lambda delta, eps, rate: -rate / (delta**2 + eps**2)
    ),
    "counterdiabatic_delta_not_squared": _function(
        "counterdiabatic_amplitude", lambda delta, eps, rate: -delta * rate / (delta + eps**2)
    ),
    "pulse_t2_without_delta": _function(
        "bounded_pulse_times",
        _pulse_times(_asin_arg, lambda d, b: (b**2 - d**2) / math.sqrt(3 * b**2 - d**2)),
    ),
    "pulse_asin_extra_delta_squared": _function(
        "bounded_pulse_times",
        _pulse_times(lambda d, b, w: w**2 / (4.0 * b**2 + d**2), _atan_arg),
    ),
    "pulse_guard_strict": _function("bounded_pulse_times", _strict_guard),
    # task factory wiring at non-default kwargs
    "target_from_default_delta": _factory(
        _replace(
            lambda env, eps0: dataclasses.replace(env, target=LandauZener().ground_state(eps0))
        )
    ),
    "target_at_eps_5": _factory(
        _replace(lambda env, eps0: dataclasses.replace(env, target=env.model.ground_state(5.0)))
    ),
    "epsilon0_dropped": _factory(_drop("epsilon0")),
    "initial_angle_default_delta": _factory(
        _replace(
            lambda env, eps0: dataclasses.replace(
                env, model=dataclasses.replace(env.model, initial_angle=math.atan2(1.0, eps0))
            )
        )
    ),
    "horizon_forced_25": _factory(_replace(lambda env, eps0: dataclasses.replace(env, horizon=25))),
    "dt_dropped": _factory(_drop("dt")),
    "action_bound_dropped": _factory(_drop("action_bound")),
    # reference policy
    "reference_sweep_left_sampled": _reference(_left_sampled_sweep),
    "reference_without_y_column": _reference(
        lambda env: task_module.time_optimal_sweep(env)[:, :1]
    ),
}


# checks that must fail for each mutant; the task_wiring mutants are the ones not listed
KILLED_BY = {
    "counterdiabatic_sign": ("counterdiabatic_driving",),
    "missing_half_gap": ("static_bias_rabi", "lz_finite_sweep_exact"),
    "missing_half_bias": ("static_bias_rabi", "lz_finite_sweep_exact"),
    "missing_half_counterdiabatic": ("counterdiabatic_driving",),
    "swapped_bias_sign": ("bounded_minimum_time",),
    "swapped_initial_state": ("static_bias_rabi",),
    "jump_sigma_y": ("dephasing_decay",),
    "jump_rate_doubled": ("dephasing_decay",),
    "sy_is_sigma_x": ("observables", "dephasing_decay"),
    "sz_flipped": ("observables",),
    "counterdiabatic_without_delta": ("counterdiabatic_driving",),
    "counterdiabatic_delta_not_squared": ("counterdiabatic_driving",),
    "pulse_t2_without_delta": ("bounded_minimum_time", "bounded_time_value"),
    "pulse_asin_extra_delta_squared": ("bounded_time_value",),
    "pulse_guard_strict": ("bounded_minimum_time",),
}


def test_unmutated_model_breaks_no_check():
    assert _broken_checks() == []


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_breaks_its_checks(name, monkeypatch):
    MUTANTS[name](monkeypatch)
    expected = KILLED_BY.get(name, ("task_wiring",))
    assert _broken_checks([getattr(validation, f"check_{c}") for c in expected]) == list(expected)
