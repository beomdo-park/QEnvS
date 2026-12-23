"""Checks of the unitary-rewind task: known optima, certificate, independent simulations."""

from __future__ import annotations

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from qenvs.certificates import (
    REWIND_NO_JOINT_BOUND,
    check_rewind_certificate,
    icosahedral_rotations,
    load_rewind_certificate,
)
from qenvs.envs.rewind import PAULI_LABELS, UnitaryRewind, controller_unitary
from qenvs.validation.core import CheckResult, result, skipped

MODEL = "UnitaryRewind"
BEST_3_CALLS = (2 + 3**0.5) / 4


def _random_actions(seed: int, env: UnitaryRewind) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, (env.horizon, env.action_dim))


def _reference(calls: int) -> tuple[UnitaryRewind, jax.Array]:
    from qenvs.tasks.rewind import stored_controller

    env = UnitaryRewind(calls=calls)
    return env, stored_controller(env)


def check_one_call() -> CheckResult:
    """Best score with one call is 1/2."""
    env, actions = _reference(1)
    return result(
        "one_call_optimum",
        "closed-form",
        float(env.evaluate(actions)) - 0.5,
        1e-5,
        "stored controller against the known optimum 1/2",
        MODEL,
    )


def check_three_calls() -> CheckResult:
    """Best score with three calls is 0.9330."""
    env, actions = _reference(3)
    return result(
        "three_call_optimum",
        "closed-form",
        float(env.evaluate(actions)) - BEST_3_CALLS,
        1e-5,
        "stored controller against (2 + sqrt(3)) / 4 = 0.933013",
        MODEL,
    )


def check_certificate() -> CheckResult:
    """All 192 matrix inequalities of the bound hold and give the published number."""
    report = check_rewind_certificate(*load_rewind_certificate())
    error = max(0.0, report.bound - REWIND_NO_JOINT_BOUND) if report.valid else 1.0
    return result(
        "no_joint_processing_bound",
        "certificate",
        error,
        0.0,
        f"{report.n_inequalities} inequalities, smallest eigenvalue "
        f"{report.min_eigenvalue:.1e}, bound {report.bound:.9f}",
        MODEL,
    )


def measure_and_rotate_score() -> float:
    """Best final rotation after measuring three probes one by one: no joint processing.

    The input waits in the memory. Probes in ``|0>``, ``|+>`` and ``|+i>`` pass through ``U``
    and are measured in the Z, X and Y basis. For the outcome string ``b`` the best rotation is
    the top eigenvector of ``E[p(b|U) q q^T]`` with ``q`` the quaternion of ``U``.
    """
    us = icosahedral_rotations()
    s = 0.5**0.5
    bases = [np.eye(2), np.array([[s, s], [s, -s]]), np.array([[s, s], [1j * s, -1j * s]])]
    # U = q0 - i (q1 X + q2 Y + q3 Z)
    q = np.stack([us[:, 0, 0].real, -us[:, 1, 0].imag, us[:, 1, 0].real, -us[:, 0, 0].imag], 1)
    total = 0.0
    for outcome in product((0, 1), repeat=3):
        p = np.ones(len(us))
        for b, k in zip(bases, outcome, strict=True):
            p = p * np.abs(np.einsum("i,nij,j->n", b[:, k].conj(), us, b[:, 0])) ** 2
        total += np.linalg.eigvalsh(np.einsum("n,ni,nj->ij", p, q, q) / len(us))[-1]
    return float(total)


def check_measure_and_rotate() -> CheckResult:
    """A controller without joint processing stays below the bound."""
    score = measure_and_rotate_score()
    return result(
        "measure_and_rotate_below_bound",
        "constraint",
        max(0.0, score - REWIND_NO_JOINT_BOUND),
        0.0,
        f"measuring each returned qubit scores {score:.4f}",
        MODEL,
    )


def haar_quadrature(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Euler-angle product rule for the Haar measure, exact at the degree needed here."""
    x, w = np.polynomial.legendre.leggauss(n)
    alpha = 4 * np.pi * np.arange(2 * n) / (2 * n)
    a, b, c = np.meshgrid(alpha, np.arccos(x), alpha, indexing="ij")
    z = lambda t: np.stack([np.exp(-0.5j * t), 0 * t, 0 * t, np.exp(0.5j * t)], -1)  # noqa: E731
    zs = [z(t).reshape(*t.shape, 2, 2) for t in (a, c)]
    cos, sin = np.cos(b / 2), np.sin(b / 2)
    y = np.stack([cos, -sin, sin, cos], -1).reshape(*b.shape, 2, 2)
    weights = np.broadcast_to(w[None, :, None], a.shape) / (2 * (2 * n) ** 2)
    return (zs[0] @ y @ zs[1]).reshape(-1, 2, 2), weights.ravel()


def check_group_average() -> CheckResult:
    """The 60-rotation average equals an Euler-angle quadrature of the Haar measure."""
    us, weights = haar_quadrature()
    error = 0.0
    for calls in (3, 4):
        env = UnitaryRewind(calls=calls)
        ws = np.random.default_rng(calls).normal(size=(2, calls + 1, 8, 8))
        ws = jnp.asarray(np.linalg.qr(ws[0] + 1j * ws[1])[0])
        full = float(jnp.dot(env.pass_probabilities(ws, jnp.asarray(us)), jnp.asarray(weights)))
        error = max(error, abs(full - float(env.evaluate_unitaries(ws))))
    return result(
        "group_average_is_haar",
        "numerics",
        error,
        1e-5,
        "random controllers, 3 and 4 calls, against a 6912-point product quadrature",
        MODEL,
    )


def check_sampled_reward() -> CheckResult:
    """The mean of sampled rewards agrees with the exact pass probability."""
    env, actions = _reference(3)
    actions = actions.at[1, 10].add(1.0)  # away from the optimum, so the score is mid-range
    n = 20_000
    episodes = jax.random.split(jax.random.PRNGKey(7), n)
    rewards = jax.jit(jax.vmap(lambda k: env.rollout(actions, k)[1].sum()))(episodes)
    p = float(env.evaluate(actions))
    sigmas = (float(rewards.mean()) - p) / (p * (1 - p) / n) ** 0.5
    return result(
        "sampled_reward",
        "statistics",
        sigmas,
        4.0,
        f"{n} episodes, exact probability {p:.4f}; error in standard errors",
        MODEL,
    )


def check_known_rotation() -> CheckResult:
    """Idle control passes with certainty if ``U = 1`` and with ``|tr U^4|^2 / 4`` otherwise."""
    env = UnitaryRewind()
    idle = jnp.broadcast_to(jnp.eye(8), (4, 8, 8))
    us = np.concatenate([np.eye(2)[None], icosahedral_rotations()[::7]])
    exact = np.abs(np.trace(np.linalg.matrix_power(us, 4), axis1=1, axis2=2)) ** 2 / 4
    got = np.asarray(env.pass_probabilities(idle, jnp.asarray(us)))
    return result(
        "idle_control",
        "closed-form",
        float(np.abs(got - exact).max()),
        1e-5,
        "pass probability |tr U^4|^2 / 4 for nine rotations, 1 for U = 1",
        MODEL,
    )


def check_qutip() -> CheckResult:
    """The same episodes built gate by gate in QuTiP, on the full four-qubit space."""
    name, tol = "qutip_cross_check", 1e-5
    try:
        import qutip as qt
    except ImportError:
        return skipped(name, "cross-check", tol, "qutip not installed", MODEL)
    env = UnitaryRewind()
    actions = _random_actions(5, env)
    one = {"I": qt.qeye(2), "X": qt.sigmax(), "Y": qt.sigmay(), "Z": qt.sigmaz()}
    us = icosahedral_rotations()[[3, 17, 41]]
    bell = qt.tensor(qt.basis(2, 0), qt.basis(2, 0)) + qt.tensor(qt.basis(2, 1), qt.basis(2, 1))
    bell = bell.unit()
    test = qt.tensor(bell * bell.dag(), qt.qeye(2), qt.qeye(2))
    exact = []
    for u in us:
        call = qt.tensor(qt.qeye(2), qt.Qobj(u), qt.qeye(2), qt.qeye(2))
        psi = qt.tensor(bell, qt.basis(2, 0), qt.basis(2, 0))
        for angles in actions:
            for angle, label in zip(angles, PAULI_LABELS, strict=True):
                generator = qt.tensor(qt.qeye(2), *(one[c] for c in label))
                # P^2 = 1, so the exponential is a sum of two terms
                psi = np.cos(angle / 2) * psi - 1j * np.sin(angle / 2) * (generator * psi)
            psi = call * psi
        exact.append(qt.expect(test, psi))
    ws = jax.vmap(controller_unitary)(jnp.asarray(actions))
    got = np.asarray(env.pass_probabilities(ws, jnp.asarray(us)))
    error = float(np.abs(got - np.array(exact)).max())
    return result(name, "cross-check", error, tol, "random angles, three rotations", MODEL)


CHECKS = (
    check_one_call,
    check_three_calls,
    check_certificate,
    check_measure_and_rotate,
    check_group_average,
    check_sampled_reward,
    check_known_rotation,
    check_qutip,
)
