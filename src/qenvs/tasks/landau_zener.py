"""Landau-Zener task: ground state to ground state through an avoided crossing."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from qenvs.envs.base import Environment
from qenvs.envs.state_transfer import StateTransfer
from qenvs.models.landau_zener import LandauZener, bounded_pulse_times
from qenvs.registry import register


def _landau_zener(**kw: object) -> Environment:
    delta = float(kw.pop("delta", 1.0))
    epsilon0 = float(kw.pop("epsilon0", 5.0))
    gamma_phi = float(kw.pop("gamma_phi", 0.0))
    y_control = bool(kw.pop("y_control", False))
    kw.setdefault("horizon", 25)
    kw.setdefault("dt", 0.2)
    kw.setdefault("action_bound", 5.0)
    model = LandauZener(
        delta=delta,
        gamma_phi=gamma_phi,
        initial_angle=math.atan2(delta, epsilon0),  # ground state at eps = -epsilon0
        y_control=y_control,
    )
    target = model.ground_state(epsilon0)  # pure target kept as a ket: exact, differentiable
    return StateTransfer(model=model, target=target, **kw)  # type: ignore[arg-type]


def _interval_means(
    pieces: list[tuple[float, float, float]], horizon: int, dt: float
) -> np.ndarray:
    """Mean of a piecewise-constant function over each control step."""
    means = np.zeros(horizon)
    for k in range(horizon):
        lo, hi = k * dt, (k + 1) * dt
        means[k] = sum(v * max(0.0, min(hi, b) - max(lo, a)) for a, b, v in pieces) / dt
    return means


def time_optimal_sweep(env: Environment) -> jnp.ndarray:
    """Time-optimal bounded pulse (+B, 0, -B), then ``eps = +epsilon0``, as interval means.

    ``B = action_bound`` must equal the endpoint bias ``epsilon0``, which is read from the
    nominal model as ``delta / tan(initial_angle)``. Without ``delta > 0``, ``epsilon0 = B >=
    delta`` or ``T >= T_min`` the closed form does not apply and the linear sweep from
    ``-epsilon0`` to ``+epsilon0`` (sampled at step midpoints) is returned. With
    ``y_control=True`` a second, zero column is added. On the default task the final fidelity
    is 0.999750 (zero action: 0.3829).
    """
    model = env.model
    bound, horizon, dt = float(env.action_bound), env.horizon, env.dt
    delta, angle = float(model.delta), float(model.initial_angle)
    eps0 = delta / math.tan(angle) if angle > 0 else bound
    exact = 0.0 < delta <= bound and math.isclose(eps0, bound, rel_tol=1e-6)
    if exact:
        t1, t2 = bounded_pulse_times(delta, bound)
        exact = 2 * t1 + t2 <= horizon * dt
    if exact:
        pieces = [
            (0.0, t1, bound),
            (t1, t1 + t2, 0.0),
            (t1 + t2, 2 * t1 + t2, -bound),
            (2 * t1 + t2, horizon * dt, eps0),
        ]
        eps = _interval_means(pieces, horizon, dt)
    else:
        eps = eps0 * (-1.0 + 2.0 * (np.arange(horizon) + 0.5) / horizon)
    actions = np.zeros((horizon, env.action_dim))
    actions[:, 0] = eps
    return jnp.asarray(actions)


register(
    "qubit/LandauZener-v0",
    _landau_zener,
    description=(
        "Move a qubit from the ground state at bias -epsilon0 to the ground state at +epsilon0 "
        "through the avoided crossing of H = delta sigma_x/2 + eps(t) sigma_z/2, with the bias "
        "eps(t) as the control (optionally sigma_y/2 as a second control). Reward per step = "
        "fidelity gain. The episode length is part of the physics: for T = pi/delta an idle "
        "control (eps = 0) already reaches F = 1, the default T = 5 avoids that "
        "(zero action 0.383, linear sweep 0.534, time-optimal pulse 0.99975)."
    ),
    model="qenvs.models.LandauZener",
    references=(
        "Landau, Phys. Z. Sowjetunion 2, 46 (1932)",
        "Zener, Proc. R. Soc. A 137, 696 (1932)",
        "Vitanov & Garraway, Phys. Rev. A 53, 4288 (1996)",
        "Hegerfeldt, Phys. Rev. Lett. 111, 260501 (2013), arXiv:1305.6403",
        "Berry, J. Phys. A 42, 365303 (2009)",
        "Roland & Cerf, Phys. Rev. A 65, 042308 (2002)",
    ),
    reference=time_optimal_sweep,
    units={
        "energy": "units of the gap delta (delta = 1 unless the task exposes a delta kwarg)",
        "time": "units of 1/delta; hbar = 1",
        "rates": "dephasing rate in units of delta",
        "control": (
            "bias eps multiplies sigma_z/2 (units of delta); with y_control=True the second "
            "control multiplies sigma_y/2"
        ),
    },
    kwargs={
        "horizon": "int, control steps per episode (default 25)",
        "dt": "float, control period (default 0.2; T = 5)",
        "action_bound": "float, |action| <= action_bound (default 5.0)",
        "delta": "float, minimum gap (default 1.0)",
        "epsilon0": "float, endpoint bias; start at -epsilon0, target at +epsilon0 (default 5.0)",
        "gamma_phi": "float, pure dephasing rate; >0 switches to Lindblad dynamics (default 0)",
        "y_control": "bool, add the sigma_y/2 control (default False)",
    },
)
