"""Unitary-rewind task: the agent owns a quantum memory and sees one pass or fail bit."""

from __future__ import annotations

from importlib import resources

import jax.numpy as jnp
import numpy as np

from qenvs.envs.base import Environment
from qenvs.envs.rewind import UnitaryRewind
from qenvs.registry import register


def _rewind(**kw: object) -> Environment:
    return UnitaryRewind(**kw)  # type: ignore[arg-type]


def stored_controller(env: Environment) -> jnp.ndarray:
    """Angles of the best known controller for 1 or 3 calls, found by gradient ascent."""
    path = resources.files("qenvs") / "data" / "rewind_reference.npz"
    with path.open("rb") as f, np.load(f) as z:
        name = f"calls{env.horizon - 1}"
        if name not in z.files:
            msg = f"no stored controller for calls={env.horizon - 1}; use calls=1 or calls=3"
            raise ValueError(msg)
        return jnp.asarray(z[name])


register(
    "rewind/Practice-v0",
    _rewind,
    description=(
        "Undo an unknown Haar-random qubit rotation U after calling it 3 times. The agent "
        "controls the qubit and two memory qubits with one general three-qubit unitary per step "
        "and sees only the step number. Reward: one sampled pass or fail bit at the end. With 3 "
        "calls no controller without joint processing scores above 0.830971 (certified, any "
        "memory size); the best known controller scores 0.933013."
    ),
    model="UnitaryRewind",
    references=(
        "Yoshida, Soeda & Murao, Phys. Rev. Lett. 131, 120602 (2023), arXiv:2209.02907",
        "Mo et al., npj Quantum Information (2025), arXiv:2403.03761",
    ),
    reference=stored_controller,
    units={"angle": "rad; every action is a rotation angle with period 2 pi (up to a sign)"},
    kwargs={"calls": "int, uses of U before the test, 1 to 4 (default 3)"},
)
