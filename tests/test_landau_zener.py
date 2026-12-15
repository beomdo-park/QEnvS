"""LandauZener model, its physics checks and task API (qubit/LandauZener-v0)."""

import math

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qenvs
from qenvs.distributions import TruncatedNormal
from qenvs.models import LandauZener
from qenvs.models.landau_zener import bounded_pulse_times, counterdiabatic_amplitude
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
    assert counterdiabatic_amplitude(1.0, 0.0, 10.0) == pytest.approx(-10.0)


# ------------------------------------------------------------- mutation tests
def _broken_checks():
    """Names of the checks that fail (or raise) under the current, possibly mutated, model."""
    broken = []
    for check in validation.CHECKS:
        try:
            r = check()
        except Exception as e:  # a mutant may break a check by raising
            broken.append(f"{check.__name__}: {type(e).__name__}")
            continue
        if not r.passed and not r.skipped:
            broken.append(r.name)
    return broken


def _controls(bias, y):
    """Mutant control list: ``bias`` always, ``y`` only when the model has ``y_control``."""
    return lambda self: [bias, *([y] if self.y_control else [])]


def _swapped_initial_state(self):
    ket = jnp.cos(self.initial_angle / 2) * dq.basis(2, 1) - jnp.sin(
        self.initial_angle / 2
    ) * dq.basis(2, 0)
    return ket.todm() if self.is_open else ket


MUTANTS = {
    "counterdiabatic_sign": ("controls", _controls(0.5 * dq.sigmaz(), -0.5 * dq.sigmay())),
    "missing_half_gap": ("drift", lambda self: self.delta * dq.sigmax()),
    "missing_half_bias": ("controls", _controls(dq.sigmaz(), 0.5 * dq.sigmay())),
    "missing_half_counterdiabatic": ("controls", _controls(0.5 * dq.sigmaz(), dq.sigmay())),
    "swapped_bias_sign": ("controls", _controls(-0.5 * dq.sigmaz(), 0.5 * dq.sigmay())),
    "swapped_initial_state": ("initial_state", _swapped_initial_state),
}


def test_unmutated_model_breaks_no_check():
    assert _broken_checks() == []


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_breaks_at_least_one_check(name, monkeypatch):
    method, impl = MUTANTS[name]
    monkeypatch.setattr(LandauZener, method, impl)
    broken = _broken_checks()
    assert broken, f"mutant {name} passed every check"
