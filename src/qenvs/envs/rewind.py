"""Unitary rewind: undo an unknown qubit rotation with a quantum memory.

The agent owns two memory qubits and learns from one pass or fail bit per episode. See
``docs/models/unitary_rewind.md`` for the task, the reference lines and what they prove.
"""

from __future__ import annotations

from functools import reduce
from itertools import product
from typing import ClassVar

import dynamiqs as dq
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from qenvs import keys
from qenvs.certificates import icosahedral_rotations
from qenvs.envs.base import Environment, EnvState, TimeStep

MAX_CALLS = 4
"""The group average behind ``evaluate`` is exact up to this number of calls."""

UNITARY_TOL = 1e-4
"""Largest entry of ``|W^dag W - 1|`` for which a matrix counts as unitary (float32 safe)."""

_SINGLE = (
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)
PAULI_LABELS: tuple[str, ...] = tuple("".join(p) for p in product("IXYZ", repeat=3))[1:]
"""Order of the 63 rotations of one action; the letters act on ``S``, ``M1``, ``M2``."""

_PAULIS = np.array(
    [reduce(np.kron, [_SINGLE["IXYZ".index(c)] for c in label]) for label in PAULI_LABELS]
)


def controller_unitary(angles: Array) -> Array:
    """The 8 x 8 unitary of one action.

    ``W = R_63 ... R_2 R_1`` with ``R_k = exp(-i angles[k] P_k / 2)`` and ``P_k`` the ``k``-th
    entry of :data:`PAULI_LABELS`, so ``R_1`` acts first. The qubit order is ``S, M1, M2``.
    """
    angles = jnp.asarray(angles)
    # half precision would give matrices that fail the unitarity test
    angles = angles.astype(jnp.promote_types(angles.dtype, jnp.float32))
    paulis = jnp.asarray(_PAULIS, dtype=jnp.result_type(angles.dtype, jnp.complex64))

    def rotate(w: Array, x: tuple[Array, Array]) -> tuple[Array, None]:
        angle, pauli = x
        return jnp.cos(angle / 2) * w - 1j * jnp.sin(angle / 2) * (pauli @ w), None

    return jax.lax.scan(rotate, jnp.eye(8, dtype=paulis.dtype), (angles, paulis))[0]


def haar_rotation(key: Array) -> Array:
    """One SU(2) matrix from the Haar measure (a normalised Gaussian quaternion)."""
    q = jax.random.normal(key, (4,))
    a, b, c, d = q / jnp.linalg.norm(q)
    return jnp.array([[a - 1j * d, -c - 1j * b], [c - 1j * b, a + 1j * d]])


def _initial() -> Array:
    """Bell state of ``R`` and ``S``, memory in ``|00>``; shape ``(2, 8)`` (``R``; ``S M1 M2``)."""
    return jnp.zeros((2, 8), jnp.result_type(complex)).at[0, 0].set(0.5**0.5).at[1, 4].set(0.5**0.5)


def _control(psi: Array, w: Array) -> Array:
    """Apply a controller unitary; a matrix that is not unitary destroys the state."""
    gram = w.conj().T @ w
    unitary = jnp.max(jnp.abs(gram - jnp.eye(8))) <= UNITARY_TOL
    # one Newton step to the nearest unitary: stretching W inside the tolerance gains no score
    w = w @ (1.5 * jnp.eye(8) - 0.5 * gram)
    return jnp.where(unitary, psi @ w.T, jnp.zeros_like(psi))


def _call(psi: Array, u: Array) -> Array:
    """Apply the hidden rotation to ``S``."""
    return jnp.einsum("as,rsm->ram", u, psi.reshape(2, 2, 4)).reshape(2, 8)


def _pass_probability(psi: Array) -> Array:
    """Probability of the initial Bell state of ``R`` and ``S``."""
    amplitudes = jnp.einsum("rrm->m", psi.reshape(2, 2, 4))
    return jnp.sum(jnp.abs(amplitudes) ** 2) / 2


class RewindState(EnvState):
    """Environment state. ``rotation`` is the hidden ``U``: never give this object to a policy."""

    rotation: Array


class UnitaryRewind(Environment):
    """Apply the inverse of an unknown rotation ``U`` after using ``U`` ``calls`` times.

    Each step applies the action to the qubit ``S`` and the memory ``M1, M2``, then ``U`` to
    ``S``. After ``calls + 1`` steps ``S`` is tested against its reference qubit; the last ``U``
    belongs to this test. The reward is the sampled test result (0 or 1) at the last step and 0
    before it.

    The observation is the step number divided by the horizon. ``U``, the quantum state and the
    pass probability are not in the observation or in ``info``. The functional API is a trusted
    interface: ``EnvState`` holds ``U`` and the episode key regenerates it, so a learner that
    claims to use rewards only must see observations and rewards only.

    Actions are 63 periodic angles, see :func:`controller_unitary`; they are not clipped.
    ``step_unitary``, ``rollout_unitaries`` and ``evaluate_unitaries`` take the 8 x 8 matrices
    directly. A matrix that is not unitary makes the test fail.

    Attributes:
        calls: number of uses of ``U`` before the test, 1 to 4.
    """

    pulse_controls: ClassVar[bool] = False

    calls: int = eqx.field(static=True, default=3)

    def __check_init__(self) -> None:
        """Reject call numbers for which ``evaluate`` would not be exact."""
        if isinstance(self.calls, bool) or not isinstance(self.calls, int):
            msg = f"calls must be an integer, got {self.calls!r}"
            raise TypeError(msg)
        if not 1 <= self.calls <= MAX_CALLS:
            msg = f"calls must be between 1 and {MAX_CALLS}, got {self.calls}"
            raise ValueError(msg)

    @property
    def action_dim(self) -> int:
        return len(PAULI_LABELS)

    @property
    def observation_dim(self) -> int:
        return 1

    @property
    def action_bound(self) -> float:
        """Half a period of the angles: the range of a Gymnasium action space, not a clip."""
        return float(np.pi)

    @property
    def horizon(self) -> int:
        return self.calls + 1

    def info(self, state: EnvState) -> dict[str, Array]:
        """Calls used so far; deliberately no score."""
        return {"calls_used": jnp.minimum(state.step, self.calls)}

    def _timestep(self, state: RewindState, reward: Array) -> TimeStep:
        return TimeStep(
            observation=jnp.atleast_1d(state.step / self.horizon),
            reward=reward,
            done=state.step >= self.horizon,
            info=self.info(state),
        )

    def _state(self, psi: Array, step: Array, key: Array, rotation: Array) -> RewindState:
        qstate = dq.asqarray(psi.reshape(16, 1), dims=(2, 2, 2, 2))
        return RewindState(qstate=qstate, t=step, step=step, key=key, rotation=rotation)

    def reset(self, key: Array) -> tuple[RewindState, TimeStep]:
        rotation = haar_rotation(keys.parameter_key(key, "rotation"))
        state = self._state(_initial(), jnp.asarray(0), key, rotation)
        return state, self._timestep(state, jnp.asarray(0.0))

    def step(self, state: RewindState, action: Array) -> tuple[RewindState, TimeStep]:
        return self.step_unitary(state, controller_unitary(action))

    def step_unitary(self, state: RewindState, w: Array) -> tuple[RewindState, TimeStep]:
        """:meth:`step` with the 8 x 8 unitary on ``S, M1, M2`` in place of the angles."""
        psi = state.qstate.to_jax().reshape(2, 8)
        psi = _call(_control(psi, jnp.asarray(w)), state.rotation)
        step = state.step + 1
        draw = jax.random.uniform(keys.measurement_key(state.key, step, 0))
        passed = (step == self.horizon) & (draw < _pass_probability(psi))
        new = self._state(psi, step, state.key, state.rotation)
        return new, self._timestep(new, passed.astype(jnp.result_type(float)))

    def rollout(self, actions: Array, key: Array | None = None) -> tuple[RewindState, Array]:
        """One episode of fixed ``actions`` ``(horizon, 63)``: final state and rewards."""
        return self.rollout_unitaries(jax.vmap(controller_unitary)(jnp.asarray(actions)), key)

    def rollout_unitaries(self, ws: Array, key: Array | None = None) -> tuple[RewindState, Array]:
        """One episode of fixed unitaries ``(horizon, 8, 8)``: final state and rewards."""
        self._check_length(ws)
        state0, _ = self.reset(jax.random.PRNGKey(0) if key is None else key)

        def body(state: RewindState, w: Array) -> tuple[RewindState, Array]:
            state, ts = self.step_unitary(state, w)
            return state, ts.reward

        return jax.lax.scan(body, state0, ws)

    def evaluate(self, actions: Array) -> Array:
        """Exact pass probability of fixed ``actions``, averaged over ``U``; for reporting only."""
        return self.evaluate_unitaries(jax.vmap(controller_unitary)(jnp.asarray(actions)))

    def evaluate_unitaries(self, ws: Array) -> Array:
        """:meth:`evaluate` for unitaries ``(horizon, 8, 8)`` that do not depend on ``U``."""
        return jnp.mean(self.pass_probabilities(ws, jnp.asarray(icosahedral_rotations())))

    def pass_probabilities(self, ws: Array, rotations: Array) -> Array:
        """Pass probability for each given hidden rotation, shape ``(len(rotations),)``."""
        self._check_length(ws)
        dtype = jnp.result_type(complex)

        def one(u: Array) -> Array:
            psi = _initial()
            for w in ws:
                psi = _call(_control(psi, w), u)
            return _pass_probability(psi)

        return jax.vmap(one)(rotations.astype(dtype))

    def _check_length(self, ws: Array) -> None:
        if len(ws) != self.horizon:
            msg = f"expected {self.horizon} steps (calls + 1), got {len(ws)}"
            raise ValueError(msg)
