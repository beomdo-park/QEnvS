"""Unitary-rewind task: physics, information boundary, certificate and mutation tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qenvs
from qenvs import certificates, toolkit
from qenvs.envs import rewind
from qenvs.envs.rewind import UnitaryRewind, controller_unitary
from qenvs.tasks.rewind import stored_controller
from qenvs.validation import rewind as checks

ID = "rewind/Practice-v0"
KEY = jax.random.PRNGKey(20261223)


def random_unitaries(seed, n=4):
    x = np.random.default_rng(seed).normal(size=(2, n, 8, 8))
    return np.linalg.qr(x[0] + 1j * x[1])[0]


@pytest.fixture(scope="module")
def env():
    return qenvs.make(ID)


@pytest.fixture(scope="module")
def certificate():
    return certificates.load_rewind_certificate()


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_validation_check_passes(check):
    r = check()
    assert r.passed or r.skipped, r


# ------------------------------------------------------------------ information boundary
def test_policy_inputs_do_not_depend_on_the_rotation(env):
    actions = stored_controller(env)

    def seen(key):
        state, ts = env.reset(key)
        out = [(ts.observation, ts.reward, ts.done, ts.info)]
        for a in actions:
            state, ts = env.step(state, a)
            out.append((ts.observation, ts.reward, ts.done, ts.info))
        return out, state.rotation

    (first, u1), (second, u2) = (seen(jax.random.PRNGKey(i)) for i in (1, 2))
    assert not np.allclose(u1, u2)
    for a, b in zip(first[:-1], second[:-1], strict=True):
        jax.tree.map(np.testing.assert_array_equal, a, b)
    assert set(first[-1][3]) == {"calls_used"}
    assert int(first[-1][3]["calls_used"]) == 3


def test_knowing_the_rotation_would_give_a_perfect_score(env):
    # why the state and the key must stay hidden: one local gate then solves the task
    state, _ = env.reset(KEY)
    undo = np.linalg.matrix_power(np.asarray(state.rotation).conj().T, 4)
    ws = np.stack([np.eye(8)] * 3 + [np.kron(undo, np.eye(4))])
    p = env.pass_probabilities(jnp.asarray(ws), state.rotation[None])
    assert float(p[0]) == pytest.approx(1.0, abs=1e-6)


def test_no_reward_after_the_test(env):
    state, _ = env.rollout(stored_controller(env), KEY)
    for _ in range(3):
        state, ts = env.step(state, jnp.zeros(env.action_dim))
        assert float(ts.reward) == 0.0
        assert bool(ts.done)


def test_rotations_and_draws_differ_between_episodes(env):
    ks = jax.random.split(KEY, 4000)
    us = np.asarray(jax.vmap(lambda k: env.reset(k)[0].rotation)(ks))
    assert np.abs(us @ us.conj().swapaxes(1, 2) - np.eye(2)).max() < 1e-6
    traces = np.trace(us, axis1=1, axis2=2).real
    assert len(np.unique(traces.round(6))) > 3900
    # Haar moments of the character: E tr^2 = 1, E tr^4 = 2
    assert np.mean(traces**2) == pytest.approx(1, abs=4 * (1 / 4000) ** 0.5)
    assert np.mean(traces**4) == pytest.approx(2, abs=4 * (10 / 4000) ** 0.5)
    again = np.asarray(jax.vmap(lambda k: env.reset(k)[0].rotation)(ks))
    np.testing.assert_array_equal(us, again)


# ------------------------------------------------------------------------------ actions
def test_angles_are_periodic_and_not_clipped(env):
    a = jnp.asarray(np.random.default_rng(0).uniform(-3, 3, (4, 63)))
    shift = 2 * np.pi * np.random.default_rng(1).integers(-1, 2, (4, 63))
    assert float(env.evaluate(a + shift)) == pytest.approx(float(env.evaluate(a)), abs=1e-5)


def test_parameter_shift_is_exact(env):
    a = jnp.asarray(np.random.default_rng(2).uniform(-3.1, 3.1, (4, 63)))
    grad = np.asarray(jax.grad(env.evaluate)(a))
    for t, k in ((0, 0), (1, 40), (3, 62)):
        up, down = (float(env.evaluate(a.at[t, k].add(s * np.pi / 2))) for s in (1, -1))
        assert (up - down) / 2 == pytest.approx(float(grad[t, k]), abs=1e-5)


def test_single_generators_and_their_order():
    k_x, k_zz = (rewind.PAULI_LABELS.index(p) for p in ("XII", "ZZI"))
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1.0, -1.0])
    g_x, g_zz = np.kron(x, np.eye(4)), np.kron(np.kron(z, z), np.eye(2))
    rot = lambda g, t: np.cos(t / 2) * np.eye(8) - 1j * np.sin(t / 2) * g  # noqa: E731
    w = controller_unitary(jnp.zeros(63).at[k_x].set(0.7).at[k_zz].set(1.1))
    assert k_x < k_zz
    np.testing.assert_allclose(w, rot(g_zz, 1.1) @ rot(g_x, 0.7), atol=1e-6)


@pytest.mark.parametrize(
    "bad", [2 * np.eye(8), np.zeros((8, 8)), np.full((8, 8), np.nan)], ids=["2I", "zero", "nan"]
)
def test_a_matrix_that_is_not_unitary_fails(env, bad):
    ws = jnp.asarray(random_unitaries(0)).at[1].set(bad)
    assert float(env.evaluate_unitaries(ws)) == 0.0
    rewards = jax.vmap(lambda k: env.rollout_unitaries(ws, k)[1].sum())(jax.random.split(KEY, 200))
    assert float(rewards.sum()) == 0.0


def test_stretching_a_matrix_inside_the_tolerance_gains_nothing(env):
    ws = jax.vmap(controller_unitary)(stored_controller(env))
    stretched = ws * (1 + 0.45 * rewind.UNITARY_TOL)
    score = float(env.evaluate_unitaries(stretched))
    assert score > 0.9  # accepted as unitary
    assert abs(score - float(env.evaluate_unitaries(ws))) < 3e-6


def test_angles_and_matrices_give_the_same_episodes(env):
    a = stored_controller(env)
    ws = jax.vmap(controller_unitary)(a)
    ks = jax.random.split(KEY, 50)
    by_angle = jax.vmap(lambda k: env.rollout(a, k)[1])(ks)
    by_matrix = jax.vmap(lambda k: env.rollout_unitaries(ws, k)[1])(ks)
    np.testing.assert_array_equal(by_angle, by_matrix)


def test_half_precision_angles_are_not_a_zero_score(env):
    # float16 cosines alone would fail the unitarity test, so every reward would be 0
    half = stored_controller(env).astype(jnp.float16)
    assert float(env.evaluate(half)) == pytest.approx(0.933, abs=2e-3)


def test_no_better_gates_without_memory(env):
    # local optimality of the 19/30 controller in all directions that leave the memory alone
    ws = jnp.asarray(checks.gates_without_memory())
    on_s = [k for k, p in enumerate(rewind.PAULI_LABELS) if p.endswith("II")]

    def score(x):
        angles = jnp.zeros((4, 63)).at[:, jnp.array(on_s)].set(x)
        return env.evaluate_unitaries(jax.vmap(controller_unitary)(angles) @ ws)

    x0 = jnp.zeros((4, 3))
    assert float(jnp.abs(jax.grad(score)(x0)).max()) < 1e-4
    hessian = np.asarray(jax.hessian(score)(x0)).reshape(12, 12)
    assert np.linalg.eigvalsh(hessian).max() < 1e-4


def test_vmap_over_actions_and_keys(env):
    ws = jnp.asarray(np.stack([random_unitaries(s) for s in range(5)]))
    ks = jax.random.split(KEY, 5)
    batched = jax.jit(jax.vmap(lambda w, k: env.rollout_unitaries(w, k)[1]))(ws, ks)
    single = np.stack([env.rollout_unitaries(w, k)[1] for w, k in zip(ws, ks, strict=True)])
    np.testing.assert_array_equal(batched, single)


def test_average_is_invariant_under_a_common_basis_change(env):
    ws = random_unitaries(3)
    v = np.asarray(rewind.haar_rotation(KEY))
    big = np.kron(v, np.eye(4))
    # U -> V^dag U V for all calls; the test needs the matching change on the reference side,
    # which the Bell state turns into V on S before the first and after the last step
    moved = [big @ w @ big.conj().T for w in ws]
    assert float(env.evaluate_unitaries(jnp.asarray(np.stack(moved)))) == pytest.approx(
        float(env.evaluate_unitaries(jnp.asarray(ws))), abs=1e-5
    )


def test_wrong_lengths_and_call_numbers():
    with pytest.raises(ValueError, match="between 1 and 4"):
        UnitaryRewind(calls=5)
    with pytest.raises(TypeError, match="integer"):
        UnitaryRewind(calls=3.0)
    with pytest.raises(ValueError, match="expected 4 steps"):
        UnitaryRewind().evaluate(jnp.zeros((3, 63)))
    with pytest.raises(ValueError, match="expected 4 steps"):
        UnitaryRewind().pass_probabilities(jnp.zeros((8, 8, 8)), jnp.eye(2)[None])
    with pytest.raises(ValueError, match="no stored controller"):
        stored_controller(UnitaryRewind(calls=2))


# -------------------------------------------------------------------------- certificate
def test_performance_operator_gives_the_score(env):
    omega = certificates.performance_operator()
    y, _ = certificates.load_rewind_certificate()
    _, ops = certificates.basis()
    y_matrix = np.einsum("k,kij->ij", y, ops)
    for seed in range(3):
        ws = random_unitaries(seed)
        choi = certificates.choi_operator(ws)
        score = float(env.evaluate_unitaries(jnp.asarray(ws)))
        assert np.trace(omega @ choi).real == pytest.approx(score, abs=1e-6)
        bound = certificates.REWIND_NO_JOINT_BOUND
        assert np.trace(y_matrix @ choi).real == pytest.approx(bound, abs=1e-6)


def test_routes_and_cuts_match_a_direct_enumeration():
    found = certificates.routes()
    assert len(set(found)) == 24
    assert all(r <= i for route in found for i, r in enumerate(route))
    for route in found:
        cuts = certificates.route_cuts(route)
        assert len(set(cuts)) == 7
        for cut in cuts:
            assert 0 not in cut  # the complement gives the same condition
            for i, r in enumerate(route):  # a sent qubit stays with its received qubit
                assert (2 * i + 1 in cut) == (2 * r in cut)


def test_partial_transpose_is_a_sign(certificate):
    supports, ops = certificates.basis()
    twist = np.array([[0.0, 1.0], [-1.0, 0.0]])
    for k in (3, 40, 115):
        x = ops[k].reshape((2,) * 16)
        line = supports[k][0]
        axes = list(range(16))
        axes[line], axes[line + 8] = line + 8, line
        t = x.transpose(axes)
        t = np.moveaxis(np.tensordot(twist, t, (1, line)), 0, line)
        t = np.moveaxis(np.tensordot(t, twist.T, (line + 8, 0)), -1, line + 8)
        np.testing.assert_allclose(t, -x, atol=1e-12)


@pytest.mark.parametrize("change", ["bound", "sign", "cut", "route"])
def test_a_damaged_certificate_is_rejected(certificate, change):
    y, z = (a.copy() for a in certificate)
    if change == "bound":
        y[0] -= 1e-7
    elif change == "sign":
        z[5, 3, 1 + np.abs(z[5, 3, 1:]).argmax()] *= -1
    elif change == "cut":
        z[7, 2] = 0
    else:
        with pytest.raises(ValueError, match=r"shorter|longer"):
            certificates.check_rewind_certificate(y, z[:-1])
        return
    assert not certificates.check_rewind_certificate(y, z).valid


def test_a_non_causal_term_is_rejected(certificate):
    y, z = (a.copy() for a in certificate)
    supports, _ = certificates.basis()
    y[next(i for i, s in enumerate(supports) if s and s[-1] % 2)] = 1e-3
    with pytest.raises(ValueError, match="causal"):
        certificates.check_rewind_certificate(y, z)


# ---------------------------------------------------------------------- mutation tests
def _nth_call(monkeypatch, n, change):
    original, count = rewind._call, [0]

    def mutated(psi, u):
        count[0] += 1
        return original(psi, change(u) if count[0] % 4 == n else u)

    monkeypatch.setattr(rewind, "_call", mutated)


@pytest.mark.parametrize(
    ("n", "change"),
    [(0, lambda u: u.conj().T), (2, lambda u: jnp.eye(2, dtype=u.dtype))],
    ids=["inverse in the test", "call left out"],
)
def test_wrong_physics_is_caught(monkeypatch, n, change):
    _nth_call(monkeypatch, n, change)
    assert not checks.check_three_calls().passed
    monkeypatch.undo()
    pytest.importorskip("qutip")
    _nth_call(monkeypatch, n, change)
    assert not checks.check_qutip().passed


def test_wrong_gate_order_is_caught(monkeypatch):
    pytest.importorskip("qutip")
    good = controller_unitary
    monkeypatch.setattr(checks, "controller_unitary", lambda a: good(-a).conj().T)
    assert not checks.check_qutip().passed


# ------------------------------------------------------------------------------- tools
def test_gymnasium_adapters(env):
    pytest.importorskip("gymnasium")
    from qenvs.wrappers import GymnasiumEnv
    from qenvs.wrappers.vector import GymnasiumVectorEnv

    actions = np.asarray(stored_controller(env), dtype=np.float32)
    single, vector = GymnasiumEnv(env, seed=3), GymnasiumVectorEnv(env, 6, seed=3)
    vector.reset()
    for a in actions:
        _, rewards, ended, _, infos = vector.step(np.tile(a, (6, 1)))
    assert ended.all()
    assert "calls_used" in infos
    for expected in rewards:
        single.reset()
        for a in actions:
            obs, reward, terminated, _, info = single.step(a)
        assert terminated
        assert reward == expected
        assert obs == pytest.approx([1.0])
        assert set(info) == {"calls_used"}


def test_pulse_tools_reject_the_task(env):
    from qenvs.distributions import Normal
    from qenvs.pulses import Pulse
    from qenvs.wrappers.control import ControlErrors, FiniteResolution
    from qenvs.wrappers.core import Wrapper
    from qenvs.wrappers.randomization import ParameterRandomization

    for build in (
        lambda: ControlErrors(env),
        lambda: FiniteResolution(env, 8),
        lambda: qenvs.make(ID, observation="time"),
        lambda: Pulse.from_actions(np.zeros((4, 63)), 1.0, task_id=ID),
    ):
        with pytest.raises(ValueError, match="gate angles"):
            build()
    assert not Wrapper(env).pulse_controls
    assert Wrapper(qenvs.make("qubit/StateTransfer-v0")).pulse_controls
    with pytest.raises(TypeError, match="environment with a Model"):
        ParameterRandomization(env, {"delta": Normal(0.1)})


def test_toolkit():
    info = toolkit.task_info(ID)
    assert info["defaults"]["action_dim"] == 63
    assert "dt" not in info["defaults"]
    out = toolkit.run_rollout(ID, policy="reference")
    assert out["exact_score"] == pytest.approx(0.9330127, abs=1e-5)
    assert out["return"] in (0.0, 1.0)
    with pytest.raises(ValueError, match="no control pulses"):
        toolkit.run_rollout(ID, policy="pi-pulse")
