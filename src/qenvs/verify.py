"""Independent verification of a stored control pulse (design: docs/design/pulse-verification.md).

:func:`verify_pulse` replays a :class:`~qenvs.pulses.Pulse` and reports, per check, the
measured error, the tolerance and a status. A passing report means the stored pulse is
reproduced and its result does not depend on the numerics, the truncation or the
representation that the checks cover; it does not mean the pulse is good (a pulse with
fidelity 0.5 that replays exactly passes).

Checks of this version: ``record``, ``recorded_value``, ``bounds``, ``solver``, ``grid``,
``truncation``, ``quantum_channel``, ``converter`` and ``independent_model``. ``robustness``
is not implemented yet. ``truncation`` is implemented for gate tasks on transmon models
(``levels``) and ``independent_model`` for the tasks in :data:`PAGES`; where either applies
but is not implemented (the Dicke cut ``n_max``, the other tasks) it is listed as pending and
the overall status stays ``incomplete``; ``stage_status`` gives the verdict of the
implemented checks alone.

The ``solver`` check propagates the pulse a second time without dynamiqs: one
``scipy.linalg.expm`` per sample in double precision, from the model's ``drift()``,
``controls()`` and ``jump_ops()``. Every registered env holds the controls constant over a
sample, so this product of exponentials is exact. Open models use the Lindblad generator in
the column-stacking convention of :mod:`qenvs.gates` (``vec(rho)[i + d j] = rho[i, j]``)::

    L = -i (I kron H - H^T kron I)
        + sum_k [conj(L_k) kron L_k - (1/2) I kron L_k^dag L_k - (1/2) (L_k^dag L_k)^T kron I]

``independent_model`` replays the pulse in QuTiP on a model written from the model page with
explicit matrices (Hamiltonian, collapse operators, initial state, target, basis order and
units), not converted from the model's operators, so a wrong operator, sign or channel order
in the model is visible.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np

from qenvs.envs.base import Environment, EnvState
from qenvs.pulses import Pulse, _task_units
from qenvs.registry import make

SCHEMA = "qenvs.verification/v1"

#: Checks implemented in this version, in the order they run.
CHECKS: tuple[str, ...] = (
    "record",
    "recorded_value",
    "bounds",
    "solver",
    "grid",
    "truncation",
    "quantum_channel",
    "converter",
    "independent_model",
)

#: Checks of the design that this version does not implement yet (never counted as passed).
NOT_IMPLEMENTED: tuple[str, ...] = ("robustness",)

#: Acceptance checks that this version implements for some models only. Where one applies to
#: the pulse but is not implemented for its model or task, it is listed as pending and not run.
PENDING_ACCEPTANCE: tuple[str, ...] = ("truncation", "independent_model")

STATUSES: tuple[str, ...] = ("pass", "fail", "skip", "n/a", "info", "error")

#: Exit codes of ``qenvs verify-pulse`` by overall status. 1 is an invalid input reported by
#: qenvs and 2 an argparse usage error, as for the other commands.
EXIT_CODES: dict[str, int] = {"pass": 0, "fail": 3, "error": 3, "incomplete": 4}

#: Default largest objective loss accepted by ``converter``: an error budget of the order of a
#: good single-qubit gate, a policy and not a physical constant. It is meant for fidelity; for
#: the battery objectives (energy, ergotropy) the loss is in energy units, and an energy-scaled
#: budget is part of a later stage. Set ``converter_tol`` to the budget of the experiment.
CONVERTER_TOL = 1e-4

#: Default accuracy limit: a check whose numerical tolerance (for this model and precision) is
#: larger cannot vouch for a result to the accuracy a study needs, and reports ``skip`` with
#: the advice to verify in float64 instead of passing on a loose tolerance. Set
#: ``accuracy_limit`` to what the study can accept.
ACCURACY_LIMIT = 1e-4

#: Largest dimension propagated densely by ``solver``: the Hilbert dimension for closed
#: models, the Liouville dimension (``d**2``) for open ones. Above it the check is skipped.
#: One dense complex expm of dimension 1024 took 0.56 s and 17 MB on 4 CPU cores (2048: 4.1 s).
MAX_DENSE_DIM = 1024

#: Relative excess over the amplitude bound that ``bounds`` ignores: float32 rounding (a float32
#: optimiser stores ``float32(0.1 pi)``, 2.8e-8 above the float64 bound) and unit conversions.
BOUND_RTOL = float(np.finfo(np.float32).eps)

#: Relative tolerance on time steps compared by ``record`` (as in ``Pulse.resample``).
DT_RTOL = 1e-9

#: Version of the tolerance tables below, reported with every result.
TOLERANCE_TABLE = "2026-12-21"

# Numerical tolerances of ``solver`` and ``grid`` by precision and model (``Model`` closed,
# ``Model:open`` with dissipation), measured for every registered task at its default kwargs and
# with dissipation switched on, on eleven pulses each: the reference pulse (a constant pulse at
# 0.3 of the bound for the Dicke tasks, which have none), three uniform random pulses inside the
# bound, one of them padded by half its length, zero, the full bound, bang-bang, a one-sample
# spike and asymmetric channels. Each value is ten times the largest measured error, rounded up
# to 1, 2 or 5 times a power of ten, and at least 1e-10 (float64) or 1e-5 (float32). The
# measured errors, and a check on other pulses, are in the design's implementation notes;
# ``scripts/verify_tolerances.py`` repeats the measurement. ``quantum_channel`` (gate models
# only) was measured the same way on the same pulses (``measure2 calibration``); it compares
# output states by trace distance, which is first order in an error of the map where the
# overlap distance of ``solver`` is second order, so it has its own tolerance. ``None``: not
# measured (the local Dicke battery has no jump-operator list for ``solver``). A model
# without an entry gets no tolerance: its checks report the measured error as ``info``
# unless the caller gives ``tolerances``.
TOLERANCES: dict[str, dict[str, dict[str, float | None]]] = {
    "float64": {
        "DickeBattery": {"solver": 5e-5, "grid": 5e-5},
        "DickeBattery:open": {"solver": 2e-4, "grid": 2e-4},
        "DickeBatteryLocal:open": {"solver": None, "grid": 1e-10},
        "LambdaSystem": {"solver": 2e-8, "grid": 2e-8},
        "LambdaSystem:open": {"solver": 1e-6, "grid": 1e-6},
        "LandauZener": {"solver": 1e-5, "grid": 1e-5},
        "LandauZener:open": {"solver": 5e-5, "grid": 5e-5},
        "QubitBattery": {"solver": 5e-10, "grid": 5e-10},
        "QubitBattery:open": {"solver": 1e-8, "grid": 1e-8},
        "Transmon": {"solver": 1e-10, "grid": 1e-10, "quantum_channel": 1e-10},
        "Transmon:open": {"solver": 1e-10, "grid": 1e-10, "quantum_channel": 1e-10},
        "TwoLevel": {"solver": 5e-10, "grid": 5e-10},
        "TwoLevel:open": {"solver": 1e-8, "grid": 1e-8},
        "TwoTransmon": {"solver": 1e-10, "grid": 1e-10, "quantum_channel": 5e-10},
        "TwoTransmon:open": {"solver": 1e-10, "grid": 1e-10, "quantum_channel": 2e-10},
    },
    "float32": {
        "DickeBattery": {"solver": 5e-5, "grid": 5e-5},
        "DickeBattery:open": {"solver": 2e-4, "grid": 2e-4},
        "DickeBatteryLocal:open": {"solver": None, "grid": 1e-4},
        "LambdaSystem": {"solver": 1e-5, "grid": 1e-5},
        "LambdaSystem:open": {"solver": 1e-5, "grid": 1e-5},
        "LandauZener": {"solver": 1e-5, "grid": 1e-5},
        "LandauZener:open": {"solver": 5e-5, "grid": 5e-5},
        "QubitBattery": {"solver": 1e-5, "grid": 2e-5},
        "QubitBattery:open": {"solver": 1e-5, "grid": 1e-5},
        "Transmon": {"solver": 1e-5, "grid": 5e-5, "quantum_channel": 5e-5},
        "Transmon:open": {"solver": 5e-5, "grid": 1e-4, "quantum_channel": 1e-4},
        "TwoLevel": {"solver": 1e-5, "grid": 2e-5},
        "TwoLevel:open": {"solver": 1e-5, "grid": 1e-5},
        "TwoTransmon": {"solver": 5e-3, "grid": 1e-4, "quantum_channel": 5e-1},
        "TwoTransmon:open": {"solver": 1e-1, "grid": 2e-4, "quantum_channel": 2e-1},
    },
}

# Tolerance of ``recorded_value`` when the value was recorded in the other precision: ten times
# the largest float32 against float64 difference of the objective on the same pulses, rounded
# up as above, at least 1e-5. A value recorded in the precision of the replay is compared with
# the ``grid`` tolerance of that precision, the scale of the solver's own error.
CROSS_PRECISION: dict[str, float] = {
    "DickeBattery": 1e-5,
    "DickeBattery:open": 1e-5,
    "DickeBatteryLocal:open": 1e-5,
    "LambdaSystem": 1e-5,
    "LambdaSystem:open": 1e-5,
    "LandauZener": 2e-5,
    "LandauZener:open": 1e-5,
    "QubitBattery": 1e-5,
    "QubitBattery:open": 1e-5,
    "Transmon": 1e-5,
    "Transmon:open": 2e-5,
    "TwoLevel": 1e-5,
    "TwoLevel:open": 1e-5,
    "TwoTransmon": 5e-3,
    "TwoTransmon:open": 5e-4,
}


def _model_key(model: object) -> str:
    return type(model).__name__ + (":open" if model.is_open else "")  # type: ignore[attr-defined]


def measured_tolerances(model: object, precision: str | None = None) -> dict[str, float | None]:
    """Measured tolerances for ``model`` (an instance or a key of :data:`TOLERANCES`).

    Returns ``solver``, ``grid``, ``quantum_channel``, ``recorded_value`` (same precision) and
    ``recorded_value_cross`` (other precision); ``None`` where nothing was measured.
    """
    key = model if isinstance(model, str) else _model_key(model)
    row = TOLERANCES[precision or _precision()].get(key, {})
    grid = row.get("grid")
    cross = CROSS_PRECISION.get(key)
    return {
        "solver": row.get("solver"),
        "grid": grid,
        "quantum_channel": row.get("quantum_channel"),
        "recorded_value": grid,
        "recorded_value_cross": None if grid is None or cross is None else max(grid, cross),
    }


# --------------------------------------------------------------------------- report types
@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Outcome of one check.

    Attributes:
        name: check name (one of :data:`CHECKS`).
        status: one of :data:`STATUSES`.
        error: measured error (``None`` when the check did not measure one).
        tolerance: largest accepted error (``None`` for ``n/a``, ``skip``, ``info``).
        details: JSON-compatible measured values and reasons.
        seconds: run time of the check.
    """

    name: str
    status: str
    error: float | None = None
    tolerance: float | None = None
    details: dict[str, Any] = dataclasses.field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dictionary."""
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class VerificationReport:
    """Result of :func:`verify_pulse` (plain data; :meth:`to_dict` is JSON compatible).

    Attributes:
        status: overall status against the accepted design: ``error`` if a check errored,
            else ``fail`` if one failed, else ``incomplete`` if an applicable acceptance check
            was skipped, not selected or is pending (not implemented yet), else ``pass``.
        stage_status: the same verdict over the checks this version implements.
        checks: one :class:`CheckResult` per selected check, in the order of :data:`CHECKS`.
        coverage: ``{"run": r, "applicable": a}`` over the applicable acceptance checks of the
            design, pending ones included.
        stage_coverage: the same over the checks this version implements.
        pending: applicable acceptance checks that this version does not implement yet.
        not_implemented: checks of the design that this version does not have.
        objective: name of the compared objective (``fidelity``, ``energy``, ``ergotropy``).
        task_id: the pulse's task id (``None`` if the pulse has none).
        task_kwargs: the kwargs the replay of the whole pulse was made with.
        env_override: whether a caller's ``env`` replaced the task's environment.
        model: class and scalar parameters of the replayed model, defaults included.
        solver: the env's integration method and its scalar settings.
        pulse: ``n_samples``, ``dt_ns``, ``channels``, ``units`` and ``sha256`` of the pulse.
        precision: ``float64`` or ``float32`` (JAX x64 flag) of the replay.
        recorded_precision: ``metadata['precision']`` of the pulse, ``None`` if absent.
        accuracy_limit: the accuracy limit applied (see :data:`ACCURACY_LIMIT`).
        tolerance_table: version of the tolerance tables (:data:`TOLERANCE_TABLE`).
        environment: package versions and backend.
        schema: report schema version.
    """

    status: str
    stage_status: str
    checks: tuple[CheckResult, ...]
    coverage: dict[str, int]
    stage_coverage: dict[str, int]
    pending: tuple[str, ...]
    not_implemented: tuple[str, ...]
    objective: str
    task_id: str | None
    task_kwargs: dict[str, Any]
    env_override: bool
    model: dict[str, Any]
    solver: dict[str, Any]
    pulse: dict[str, Any]
    precision: str
    recorded_precision: str | None
    accuracy_limit: float
    tolerance_table: str
    environment: dict[str, Any]
    schema: str = SCHEMA

    def check(self, name: str) -> CheckResult:
        """The result of check ``name``."""
        for c in self.checks:
            if c.name == name:
                return c
        msg = f"check {name!r} was not run; run: {[c.name for c in self.checks]}"
        raise KeyError(msg)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dictionary."""
        out = dataclasses.asdict(self)
        out["checks"] = [c.to_dict() for c in self.checks]
        out["pending"] = list(self.pending)
        out["not_implemented"] = list(self.not_implemented)
        return out


# --------------------------------------------------------------------------- replay
@dataclasses.dataclass(frozen=True)
class _Replay:
    """The pulse, its replay environment factory and the compared objective."""

    pulse: Pulse
    base: Environment
    task_id: str | None
    task_kwargs: dict[str, Any]
    make_env: Callable[[int, float], Environment]
    objective: str
    unpadded: int
    from_task: bool


def _precision() -> str:
    return "float64" if jax.config.jax_enable_x64 else "float32"


def _objective_name(env: Environment) -> str:
    reward = getattr(env, "reward", None)
    return reward if reward in ("energy", "ergotropy") else "fidelity"


def _check_env(env: object) -> Environment:
    for attr in ("model", "horizon", "dt", "action_bound", "rollout"):
        if not hasattr(env, attr):
            msg = (
                f"env must be an unwrapped qenvs environment with a model, horizon and dt "
                f"(StateTransfer, GateControl, BatteryCharging); {type(env).__name__} has no "
                f"{attr!r}"
            )
            raise ValueError(msg)
    return env  # type: ignore[return-value]


def _valid_unpadded(meta: dict[str, Any], n_samples: int) -> bool:
    u = meta.get("unpadded_n_samples")
    return isinstance(u, int) and not isinstance(u, bool) and 1 <= u <= n_samples


def _replay(pulse: Pulse, env: Environment | None) -> _Replay:
    meta = pulse.metadata
    task_id = meta.get("task_id")
    raw_kwargs = meta.get("task_kwargs")
    if raw_kwargs is not None and not isinstance(raw_kwargs, dict):
        msg = f"metadata['task_kwargs'] must be a mapping, got {type(raw_kwargs).__name__}"
        raise ValueError(msg)
    kwargs = dict(raw_kwargs or {})
    if env is None:
        if not isinstance(task_id, str):
            msg = "the pulse has no metadata['task_id']; pass the environment as env"
            raise ValueError(msg)
        try:
            base = _check_env(make(task_id, **kwargs))
        except TypeError as e:
            msg = f"metadata['task_kwargs'] is rejected by task {task_id!r}: {e}"
            raise ValueError(msg) from e

        def make_env(n: int, dt: float) -> Environment:
            return make(task_id, **{**kwargs, "horizon": n, "dt": dt})

    else:
        base = _check_env(env)

        def make_env(n: int, dt: float) -> Environment:
            return dataclasses.replace(base, horizon=n, dt=dt)  # type: ignore[type-var]

    if pulse.n_channels != base.action_dim:
        msg = (
            f"the pulse has {pulse.n_channels} channels but the environment takes "
            f"{base.action_dim} controls"
        )
        raise ValueError(msg)
    # A malformed unpadded_n_samples fails ``record``; the replays then use the whole pulse.
    unpadded = meta["unpadded_n_samples"] if _valid_unpadded(meta, pulse.n_samples) else None
    return _Replay(
        pulse=pulse,
        base=base,
        task_id=task_id if isinstance(task_id, str) else None,
        task_kwargs=kwargs,
        make_env=make_env,
        objective=_objective_name(base),
        unpadded=pulse.n_samples if unpadded is None else unpadded,
        from_task=env is None,
    )


def _run(env: Environment, samples: np.ndarray) -> tuple[EnvState, float]:
    """Replay ``samples`` through ``env``; return the final state and the objective.

    Raises ``FloatingPointError`` when the state or the objective is not finite, so that no
    check compares a NaN.
    """
    state, _ = env.rollout(jnp.asarray(samples))
    obj = float(env.info(state)[_objective_name(env)])
    if not (math.isfinite(obj) and np.all(np.isfinite(_result(state)))):
        msg = f"the env's replay returned a non-finite state or objective ({obj!r})"
        raise FloatingPointError(msg)
    return state, obj


def _matrix(x: Any) -> np.ndarray:
    to_jax = getattr(x, "to_jax", None)
    return np.asarray(to_jax() if to_jax is not None else x, dtype=np.complex128)


def _result(state: EnvState) -> np.ndarray:
    """The physical result of a replay: state (ket or density matrix) or map."""
    return _matrix(state.qstate)


def _comp_inputs(env: Environment) -> np.ndarray:
    sub = getattr(env, "subspace", None)
    return np.asarray(sub if sub is not None else range(int(env.target.shape[0])))


def _comp_columns(env: Environment) -> np.ndarray:
    """Columns of the map that act on computational inputs (``|i><j|`` for a superoperator)."""
    d = int(env.model.dim)
    idx = _comp_inputs(env)
    if env.model.is_open:
        return (idx[:, None] + d * idx[None, :]).reshape(-1)
    return idx


def _distance(a: np.ndarray, b: np.ndarray, kind: str, cols: np.ndarray | None = None) -> float:
    """Distance between two physical results of the same kind (see the design's table).

    Maps are compared on the columns of computational inputs (``cols``), with every output
    row, leakage included: a gate is defined on those inputs only. The overlap distances of
    kets and unitaries assume normalised results; :func:`_physicality` checks that.
    """
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return math.nan
    if kind == "ket":
        return float(max(0.0, 1.0 - abs(np.vdot(a.ravel(), b.ravel()))))
    if kind == "dm":
        return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(a - b))))
    if cols is not None:
        a, b = a[:, cols], b[:, cols]
    if kind == "unitary":
        return float(max(0.0, 1.0 - abs(np.trace(a.conj().T @ b)) / a.shape[1]))
    return float(np.max(np.abs(a - b)))


def _physicality(env: Environment, x: np.ndarray, kind: str) -> float:
    """Largest violation of the result's physical constraints.

    Ket: norm 1. Density matrix: trace 1, Hermitian, no negative eigenvalue. Unitary: the
    columns of computational inputs are orthonormal (leakage rows included). Superoperator:
    the output of ``|i><j|`` has trace ``delta_ij`` (trace preservation).
    """
    if not np.all(np.isfinite(x)):
        return math.nan
    if kind == "ket":
        return float(abs(np.linalg.norm(x) - 1.0))
    if kind == "dm":
        herm = float(np.max(np.abs(x - x.conj().T)))
        low = float(np.linalg.eigvalsh(0.5 * (x + x.conj().T))[0])
        return max(float(abs(np.trace(x) - 1.0)), herm, max(0.0, -low))
    idx = _comp_inputs(env)
    if kind == "unitary":
        u = x[:, idx]
        return float(np.max(np.abs(u.conj().T @ u - np.eye(len(idx)))))
    d = int(env.model.dim)
    worst = 0.0
    for i in idx:
        for j in idx:
            out = x[:, i + d * j].reshape(d, d, order="F")
            worst = max(worst, float(abs(np.trace(out) - (1.0 if i == j else 0.0))))
    return worst


def _worst(*errors: float) -> float:
    """Largest error, NaN if any is NaN (Python's ``max`` would drop a NaN)."""
    return float(np.max(np.asarray(errors, dtype=np.float64)))


def _kind(env: Environment) -> str:
    if hasattr(env, "map_dim"):
        return "superop" if env.model.is_open else "unitary"
    return "dm" if env.model.is_open else "ket"


def _info_of(env: Environment, like: EnvState, result: np.ndarray) -> float:
    """Objective of a result computed outside the env, with the subsystem dims of ``like``."""
    q = dq.asqarray(jnp.asarray(result), dims=like.qstate.dims)
    state = dataclasses.replace(like, qstate=q)
    return float(env.info(state)[_objective_name(env)])


def _liouvillian(h: np.ndarray, jumps: Sequence[np.ndarray]) -> np.ndarray:
    d = h.shape[0]
    eye = np.eye(d)
    out = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
    for lk in jumps:
        ll = lk.conj().T @ lk
        out += np.kron(lk.conj(), lk) - 0.5 * np.kron(eye, ll) - 0.5 * np.kron(ll.T, eye)
    return out


def _applied_amplitudes(env: Environment, samples: np.ndarray) -> np.ndarray:
    """The amplitudes the env applies: clipped to the bound, after its own dtype cast.

    StateTransfer and BatteryCharging cast actions to float32 before clipping, also with x64
    (``envs/state_transfer.py`` and ``envs/battery.py``); GateControl casts to the default
    float, float32 without x64 (``envs/gate.py``). The independent path replays the same
    amplitudes, so the comparison measures the integration and not that rounding.
    """
    from qenvs.envs.battery import BatteryCharging
    from qenvs.envs.state_transfer import StateTransfer

    bound = float(env.action_bound)
    x = np.asarray(samples, dtype=np.float64)
    if isinstance(env, StateTransfer | BatteryCharging) or not jax.config.jax_enable_x64:
        x = np.clip(x.astype(np.float32), np.float32(-bound), np.float32(bound))
        return x.astype(np.float64)
    return np.clip(x, -bound, bound)


def _generators(env: Environment, samples: np.ndarray) -> tuple[list[np.ndarray], bool]:
    """Per sample, ``-i H`` (closed) or the Lindblad generator (open), with the env's amplitudes."""
    model = env.model
    h0 = _matrix(model.drift())
    hk = [_matrix(c) for c in model.controls()]
    jumps = [_matrix(j) for j in model.jump_ops()]
    out = []
    for u in _applied_amplitudes(env, samples):
        h = h0 + sum((float(uk) * hc for uk, hc in zip(u, hk, strict=True)), np.zeros_like(h0))
        out.append(_liouvillian(h, jumps) if jumps else -1j * h)
    return out, bool(jumps)


def _propagate(env: Environment, samples: np.ndarray, dt: float) -> np.ndarray:
    """Exact piecewise-constant propagation with SciPy, sharing no code with dynamiqs."""
    from scipy.linalg import expm

    gens, is_open = _generators(env, samples)
    d = int(env.model.dim)
    is_gate = hasattr(env, "map_dim")
    if is_open:
        if is_gate:
            x = np.eye(d * d, dtype=np.complex128)
        else:
            rho = _matrix(env.model.initial_state())
            rho = rho @ rho.conj().T if rho.shape[1] == 1 else rho
            x = rho.reshape(-1, order="F")
    else:
        x = (
            np.eye(d, dtype=np.complex128)
            if is_gate
            else _matrix(env.model.initial_state()).reshape(-1)
        )
    for g in gens:
        x = expm(g * dt) @ x
    if is_open and not is_gate:
        return x.reshape(d, d, order="F")
    return x if is_gate else x.reshape(d, 1)


def _evolve_inputs(
    env: Environment, samples: np.ndarray, dt: float, kets: np.ndarray
) -> np.ndarray:
    """Each input ket (a column of ``kets``) evolved on its own; output density matrices."""
    from scipy.linalg import expm

    gens, is_open = _generators(env, samples)
    d = kets.shape[0]
    if is_open:
        x = np.stack([np.outer(k, k.conj()).reshape(-1, order="F") for k in kets.T], axis=1)
    else:
        x = kets.astype(np.complex128)
    for g in gens:
        x = expm(g * dt) @ x
    if is_open:
        return np.stack([x[:, i].reshape(d, d, order="F") for i in range(x.shape[1])])
    return np.einsum("in,jn->nij", x, x.conj())


def _judge(err: float, tol: float | None, limit: float) -> tuple[str, str | None]:
    """Status of a measured error.

    ``info`` without a tolerance; ``skip`` when the tolerance is above the accuracy limit,
    unless the error exceeds even that tolerance.
    """
    if tol is None:
        return "info", "no measured tolerance for this model; give tolerances to judge it"
    if err > tol:
        return "fail", None
    if tol > limit:
        reason = (
            f"this precision reproduces the model only to {tol:g}, above the accuracy limit "
            f"{limit:g}; verify in float64"
        )
        return "skip", reason
    return "pass", None


def _result_of(
    name: str, err: float, tol: float | None, limit: float, details: dict[str, Any]
) -> CheckResult:
    status, reason = _judge(err, tol, limit)
    if reason is not None:
        details = {**details, "reason": reason}
    return CheckResult(name, status, err, tol, details)


# --------------------------------------------------------------------------- checks
def _expected_channels(task_id: str, n: int) -> tuple[str, ...]:
    model = _task_units(task_id)[1]
    if model.endswith(".Transmon") and n == 2:
        return ("I", "Q")
    return tuple(f"u{k}" for k in range(n))


def _check_record(r: _Replay) -> CheckResult:
    p, base, meta = r.pulse, r.base, r.pulse.metadata
    problems: list[str] = []
    warnings: list[str] = []
    factor, from_dt = 1, p.dt_ns
    resampled = meta.get("resampled")
    if resampled is not None:
        f = resampled.get("factor") if isinstance(resampled, dict) else None
        fd = resampled.get("from_dt_ns") if isinstance(resampled, dict) else None
        if not (isinstance(f, int) and not isinstance(f, bool) and f >= 1):
            problems.append(f"metadata['resampled']['factor'] is not a positive integer: {f!r}")
        elif not (
            isinstance(fd, int | float)
            and not isinstance(fd, bool)
            and math.isfinite(fd)
            and fd > 0
        ):
            problems.append(f"metadata['resampled']['from_dt_ns'] is not a positive time: {fd!r}")
        else:
            factor, from_dt = f, float(fd)
            if abs(p.dt_ns * factor - from_dt) > DT_RTOL * from_dt:
                problems.append(
                    f"dt_ns * resampled factor = {p.dt_ns * factor!r} differs from "
                    f"from_dt_ns = {from_dt!r}"
                )
    if "unpadded_n_samples" in meta and not _valid_unpadded(meta, p.n_samples):
        problems.append(
            f"unpadded_n_samples = {meta['unpadded_n_samples']!r} is not an integer from 1 to "
            f"n_samples = {p.n_samples}"
        )
    # The task's horizon and dt: the task's own (kwargs or defaults) when the environment is
    # rebuilt from the task; with a caller's env, whose horizon and dt are replaced, only what
    # task_kwargs states.
    if r.from_task:
        task_dt, task_h = float(base.dt), int(base.horizon)
    else:
        task_dt = float(r.task_kwargs["dt"]) if "dt" in r.task_kwargs else None
        task_h = int(r.task_kwargs["horizon"]) if "horizon" in r.task_kwargs else None
    if task_dt is not None and abs(from_dt - task_dt) > DT_RTOL * task_dt:
        problems.append(f"the task's dt is {task_dt!r} but the pulse's period is {from_dt!r}")
    if task_h is not None and r.unpadded != task_h * factor:
        what = "unpadded_n_samples" if _valid_unpadded(meta, p.n_samples) else "n_samples"
        problems.append(
            f"{what} = {r.unpadded} but the task's horizon {task_h} times the "
            f"resampling factor {factor} is {task_h * factor}"
        )
    head = p.samples[: r.unpadded]
    if factor > 1:
        # Pulse.resample repeats each sample ``factor`` times; the blocks must be constant.
        if len(head) % factor:
            problems.append(
                f"the unpadded length {len(head)} is not a multiple of the resampling factor "
                f"{factor}"
            )
        else:
            blocks = head.reshape(-1, factor, p.n_channels)
            bad = int(np.sum(np.any(blocks != blocks[:, :1], axis=(1, 2))))
            if bad:
                problems.append(
                    f"{bad} of {len(blocks)} resampled blocks do not repeat one sample "
                    f"{factor} times"
                )
    tail = p.samples[r.unpadded :]
    if tail.size and np.any(tail != 0.0):
        problems.append(f"the padded tail ({len(tail)} samples) is not zero")
    task_units = None
    if r.task_id is not None:
        task_units = _task_units(r.task_id)[0]
        if p.units != task_units:
            problems.append(f"units are {p.units!r} but the task's are {task_units!r}")
        expected = _expected_channels(r.task_id, p.n_channels)
        if tuple(p.channels) != expected:
            warnings.append(
                f"channels {list(p.channels)} differ from the task's {list(expected)}; they are "
                "replayed by position, so the order is assumed to be the task's"
            )
    details = {
        "task_horizon": task_h,
        "task_dt": task_dt,
        "resampling_factor": factor,
        "unpadded_n_samples": r.unpadded,
        "n_samples": p.n_samples,
        "channels": list(p.channels),
        "units": p.units,
        "task_units": task_units,
        "problems": problems,
        "warnings": warnings,
    }
    return CheckResult("record", "fail" if problems else "pass", float(len(problems)), 0.0, details)


def _check_recorded_value(
    r: _Replay, tol: dict[str, float | None], given: float | None, limit: float
) -> CheckResult:
    recorded = r.pulse.metadata.get(r.objective)
    if not isinstance(recorded, int | float) or isinstance(recorded, bool):
        return CheckResult(
            "recorded_value",
            "n/a",
            details={"reason": f"no numeric metadata[{r.objective!r}] to compare with"},
        )
    p = r.pulse
    n_u = r.unpadded
    _, replayed = _run(r.make_env(n_u, p.dt_ns), p.samples[:n_u])
    err = abs(replayed - float(recorded))
    rec_prec = p.metadata.get("precision")
    details: dict[str, Any] = {
        "recorded": float(recorded),
        "replayed_unpadded": replayed,
        "compared_samples": n_u,
        "recorded_precision": rec_prec if rec_prec in ("float64", "float32") else None,
    }
    if n_u < p.n_samples:
        _, padded = _run(r.make_env(p.n_samples, p.dt_ns), p.samples)
        details["replayed_padded"] = padded
    if given is not None:
        return _result_of("recorded_value", err, given, limit, details)
    same, cross = tol["recorded_value"], tol["recorded_value_cross"]
    if rec_prec == _precision():
        return _result_of("recorded_value", err, same, limit, details)
    if rec_prec in ("float64", "float32"):
        return _result_of("recorded_value", err, cross, limit, details)
    # Precision not recorded: within the same-precision tolerance passes, beyond the
    # other-precision one fails, in between it cannot be decided.
    if same is not None and cross is not None and same < err <= cross:
        reason = (
            f"the error {err:.3g} is within the tolerance {cross:g} for a value recorded in the "
            f"other precision but not within {same:g} for one recorded in this precision, and "
            "metadata['precision'] is absent"
        )
        return CheckResult(
            "recorded_value",
            "info",
            err,
            None,
            {**details, "reason": reason, "tolerance_same": same, "tolerance_cross": cross},
        )
    return _result_of("recorded_value", err, same, limit, details)


def _check_bounds(r: _Replay) -> CheckResult:
    bound = float(r.base.action_bound)
    mags = np.abs(r.pulse.samples)
    peak = float(np.max(mags, initial=0.0))
    over = int(np.sum(mags > bound * (1.0 + BOUND_RTOL)))
    details = {
        "bound": bound,
        "peak": peak,
        "samples_over_bound": over,
        "samples_clipped_by_replay": int(np.sum(mags > bound)),
    }
    return CheckResult(
        "bounds", "fail" if over else "pass", max(0.0, peak - bound), bound * BOUND_RTOL, details
    )


def _check_solver(r: _Replay, tol: float | None, limit: float) -> CheckResult:
    p = r.pulse
    env = r.make_env(p.n_samples, p.dt_ns)
    kind = _kind(env)
    d = int(env.model.dim)
    dense = d * d if env.model.is_open else d
    if dense > MAX_DENSE_DIM:
        return CheckResult(
            "solver",
            "skip",
            details={
                "reason": f"dense dimension {dense} exceeds MAX_DENSE_DIM = {MAX_DENSE_DIM}",
                "dense_dimension": dense,
            },
        )
    try:
        env.model.jump_ops()
    except NotImplementedError as e:
        reason = f"the model gives no jump-operator list for an independent propagation: {e}"
        return CheckResult("solver", "skip", details={"reason": reason})
    b = float(env.action_bound)
    applied = _applied_amplitudes(env, p.samples)
    rounding = float(np.max(np.abs(applied - np.clip(p.samples, -b, b)), initial=0.0))
    state, obj = _run(env, p.samples)
    ref = _propagate(env, p.samples, p.dt_ns)
    if not np.all(np.isfinite(ref)):
        msg = "the independent propagation returned non-finite values"
        raise FloatingPointError(msg)
    result = _result(state)
    cols = _comp_columns(env) if kind in ("unitary", "superop") else None
    dist = _distance(result, ref, kind, cols)
    obj_ref = _info_of(env, state, ref)
    phys = _physicality(env, result, kind)
    # One tolerance for the three measured errors: the table was measured on the largest of
    # them. For the battery objectives the objective error is in energy units.
    details = {
        "result": kind,
        "distance": dist,
        "objective_error": abs(obj - obj_ref),
        "physicality_env": phys,
        "physicality_independent": _physicality(env, ref, kind),
        "objective_env": obj,
        "objective_independent": obj_ref,
        "env_method": type(getattr(env, "method", None)).__name__,
        "independent_method": "scipy.linalg.expm per sample, complex128",
        "max_amplitude_rounding": rounding,
        "dense_dimension": dense,
    }
    return _result_of("solver", _worst(dist, abs(obj - obj_ref), phys), tol, limit, details)


def _check_grid(r: _Replay, tol: float | None, limit: float) -> CheckResult:
    p = r.pulse
    env = r.make_env(p.n_samples, p.dt_ns)
    kind = _kind(env)
    state, obj = _run(env, p.samples)
    base = _result(state)
    cols = _comp_columns(env) if kind in ("unitary", "superop") else None
    per: dict[str, dict[str, float]] = {}
    err = 0.0
    for k in (2, 4):
        fine = p.resample(p.dt_ns / k)
        env_k = r.make_env(fine.n_samples, fine.dt_ns)
        state_k, obj_k = _run(env_k, fine.samples)
        dist = _distance(base, _result(state_k), kind, cols)
        per[f"{k}x"] = {"distance": dist, "objective": obj_k, "objective_error": abs(obj_k - obj)}
        err = _worst(err, dist, abs(obj_k - obj))
    details = {"result": kind, "objective": obj, "refined": per}
    return _result_of("grid", err, tol, limit, details)


def _check_converter(r: _Replay, bits: int | None, converter_tol: float) -> CheckResult:
    if bits is None:
        return CheckResult("converter", "n/a", details={"reason": "no bits given"})
    from qenvs.wrappers.control import quantize

    p = r.pulse
    bound = float(r.base.action_bound)
    q = np.asarray(quantize(jnp.asarray(p.samples), int(bits), bound), dtype=np.float64)
    env = r.make_env(p.n_samples, p.dt_ns)
    _, obj = _run(env, p.samples)
    _, obj_q = _run(env, q)
    loss = obj - obj_q
    clipped = np.clip(p.samples, -bound, bound)
    rounding = float(np.max(np.abs(q - clipped), initial=0.0))
    details = {
        "bits": int(bits),
        "bound": bound,
        "objective": obj,
        "objective_quantized": obj_q,
        # On the levels to float32 rounding (quantize computes in the default float).
        "on_levels": rounding <= 4 * BOUND_RTOL * bound,
        "max_rounding": rounding,
        "loss_units": "energy" if r.objective in ("energy", "ergotropy") else "fidelity",
    }
    status = "pass" if loss <= converter_tol else "fail"
    return CheckResult("converter", status, _worst(loss, 0.0), converter_tol, details)


# --------------------------------------------------------------------------- truncation
#: Steps per sample tried for the peak leakage and top-level population of ``truncation``.
SUBGRIDS: tuple[int, ...] = (1, 2, 4, 8, 16)

#: Relative change between two sub-grids below which the peaks count as converged.
SUBGRID_RTOL = 1e-2


def _cut_name(model: object) -> str | None:
    """Name of the model's truncation field (``levels`` or ``n_max``), ``None`` without one."""
    fields = {f.name for f in dataclasses.fields(model)}  # type: ignore[arg-type]
    return next((name for name in ("levels", "n_max") if name in fields), None)


def _is_gate(env: Environment) -> bool:
    return hasattr(env, "map_dim")


def _truncation_implemented(env: Environment) -> bool:
    """``truncation`` is implemented for gate tasks on models with ``levels`` (transmons)."""
    return _cut_name(env.model) == "levels" and _is_gate(env)


def _with_cut(env: Environment, levels: int) -> Environment:
    """``env`` with ``levels`` levels; a given subspace moves with the cut."""
    model = dataclasses.replace(env.model, levels=levels)  # type: ignore[type-var]
    if env.subspace is None:  # type: ignore[attr-defined]
        return dataclasses.replace(env, model=model)  # type: ignore[type-var]
    sub = getattr(model, "computational_indices", None)
    if sub is None:
        msg = (
            "the env gives a subspace but its model has no computational_indices to place it "
            "at another cut"
        )
        raise ValueError(msg)
    return dataclasses.replace(env, model=model, subspace=sub)  # type: ignore[type-var]


def _comp_block(env: Environment, m: np.ndarray) -> np.ndarray:
    """The map restricted to the computational subspace (inputs and outputs)."""
    cols = _comp_columns(env)
    return m[np.ix_(cols, cols)]


def _block_distance(a: np.ndarray, b: np.ndarray, kind: str) -> float:
    """Distance of two blocks on the computational subspace.

    Unitary blocks lose norm to leakage, so the overlap is normalised by their norms (two
    equal leaky blocks are at distance 0; the leakage is compared separately). Superoperator
    blocks: the largest entry of the difference, as in ``_distance``.
    """
    if kind == "unitary":
        norm = math.sqrt(float(np.real(np.vdot(a, a) * np.vdot(b, b))))
        return float(max(0.0, 1.0 - abs(np.vdot(a, b)) / norm)) if norm > 0 else math.nan
    return float(np.max(np.abs(a - b)))


def _top_levels(model: object) -> np.ndarray | None:
    """Basis indices with a transmon in its highest kept level, ``None`` for other models."""
    from qenvs.models.transmon import Transmon
    from qenvs.models.two_transmon import TwoTransmon

    if isinstance(model, TwoTransmon):
        n = model.levels
        i = np.arange(n * n)
        return np.flatnonzero((i // n == n - 1) | (i % n == n - 1))
    if isinstance(model, Transmon):
        return np.asarray([model.levels - 1])
    return None


def _peaks(env: Environment, samples: np.ndarray, dt: float) -> dict[str, Any]:
    """Largest leakage and top-level population over the pulse, inside each sample.

    Each computational input is propagated with SciPy on a sub-grid of ``m`` steps per sample;
    ``m`` doubles until both peaks change by less than :data:`SUBGRID_RTOL`.
    """
    from scipy.linalg import expm

    gens, is_open = _generators(env, samples)
    d = int(env.model.dim)
    idx = _comp_inputs(env)
    top = _top_levels(env.model)
    x0 = np.zeros((d * d if is_open else d, len(idx)), dtype=np.complex128)
    for c, i in enumerate(idx):
        x0[i + d * i if is_open else i, c] = 1.0
    diag = np.arange(d) * (d + 1)
    prev: tuple[float, float] | None = None
    converged = False
    for m in SUBGRIDS:
        x, leak, high = x0, 0.0, 0.0
        for g in gens:
            step = expm(g * dt / m)
            for _ in range(m):
                x = step @ x
                pops = np.real(x[diag]) if is_open else np.abs(x) ** 2
                leak = max(leak, float(np.max(1.0 - pops[idx].sum(axis=0))))
                if top is not None:
                    high = max(high, float(np.max(pops[top].sum(axis=0))))
        cur = (leak, high)
        if prev is not None and all(
            abs(a - b) <= SUBGRID_RTOL * max(abs(a), 1e-12) for a, b in zip(cur, prev, strict=True)
        ):
            converged = True
            break
        prev = cur
    return {
        "max_leakage": leak,
        "max_top_level_population": high if top is not None else None,
        "subgrid": m,
        "subgrid_converged": converged,
    }


def _check_truncation(r: _Replay, floor: float | None, limit: float) -> CheckResult:
    p = r.pulse
    env = r.make_env(p.n_samples, p.dt_ns)
    if _cut_name(env.model) is None:
        return CheckResult(
            "truncation", "n/a", details={"reason": "the model has no truncation (levels, n_max)"}
        )
    cut = int(env.model.levels)  # type: ignore[attr-defined]
    kind = _kind(env)
    rows = []
    for levels in (cut, cut + 1, cut + 2):
        e = env if levels == cut else _with_cut(env, levels)
        state, obj = _run(e, p.samples)
        leak = float(e.info(state)["leakage"])
        rows.append((obj, leak, _comp_block(e, _result(state))))

    def change(a: tuple, b: tuple) -> dict[str, float]:
        return {
            "objective": abs(b[0] - a[0]),
            "subspace_distance": _block_distance(a[2], b[2], kind),
            "leakage": abs(b[1] - a[1]),
        }

    first, second = change(rows[0], rows[1]), change(rows[1], rows[2])
    d1, d2 = _worst(*first.values()), _worst(*second.values())
    noise = 0.0 if floor is None else floor
    details: dict[str, Any] = {
        "cuts": [cut, cut + 1, cut + 2],
        "objective": [row[0] for row in rows],
        "leakage": [row[1] for row in rows],
        "change_first": first,
        "change_second": second,
        "numerical_floor": floor,
        "tolerance_source": "accuracy_limit",
    }
    dense = int(env.model.dim) ** (2 if env.model.is_open else 1)
    if dense <= MAX_DENSE_DIM:
        details["peaks"] = _peaks(env, p.samples, p.dt_ns)
    if floor is None:
        reason = (
            "no measured numerical floor for this model, so a change that grows with the cut "
            "cannot be told from round-off; give tolerances['grid'] to judge it"
        )
        return CheckResult("truncation", "info", d1, None, {**details, "reason": reason})
    if noise > limit:
        reason = (
            f"this precision reproduces the model only to {noise:g}, above the accuracy limit "
            f"{limit:g}; verify in float64"
        )
        return CheckResult("truncation", "skip", d1, None, {**details, "reason": reason})
    problems = []
    if d1 > limit:
        problems.append(
            f"the result changes by {d1:.3g} from {cut} to {cut + 1} levels, above the accuracy "
            f"limit {limit:g}"
        )
    if d2 > max(d1, noise):
        problems.append(
            f"the change grows with the cut: {d1:.3g} from {cut} to {cut + 1} levels, {d2:.3g} "
            f"from {cut + 1} to {cut + 2}"
        )
    details["problems"] = problems
    return CheckResult("truncation", "fail" if problems else "pass", d1, limit, details)


# --------------------------------------------------------------------------- quantum channel
def _stabiliser_states(n_qubits: int) -> np.ndarray:
    """The 6 one-qubit or 60 two-qubit stabiliser states, one per column (a 2-design).

    Two-qubit states are the orbit of ``|00>`` under H, S on either qubit and CNOT (control
    first), up to a global phase.
    """
    s = 1.0 / math.sqrt(2.0)
    if n_qubits == 1:
        return np.asarray(
            [[1, 0], [0, 1], [s, s], [s, -s], [s, 1j * s], [s, -1j * s]], dtype=np.complex128
        ).T
    h = np.asarray([[s, s], [s, -s]])
    ph = np.diag([1.0, 1j])
    eye = np.eye(2)
    cnot = np.eye(4)[[0, 1, 3, 2]]
    gens = [np.kron(h, eye), np.kron(eye, h), np.kron(ph, eye), np.kron(eye, ph), cnot]

    def key(v: np.ndarray) -> tuple:
        j = int(np.flatnonzero(np.abs(v) > 1e-9)[0])
        w = np.round(v * abs(v[j]) / v[j], 9) + 0.0
        return tuple(np.concatenate([w.real, w.imag]))

    start = np.asarray([1, 0, 0, 0], dtype=np.complex128)
    seen, todo, out = {key(start)}, [start], [start]
    while todo:
        v = todo.pop()
        for g in gens:
            w = g @ v
            k = key(w)
            if k not in seen:
                seen.add(k)
                todo.append(w)
                out.append(w)
    return np.stack(out, axis=1)


def _design_inputs(env: Environment) -> tuple[np.ndarray, np.ndarray] | None:
    """Embedded input kets and ideal output kets (columns) for a gate on 1 or 2 qubits."""
    k = int(env.target.shape[0])  # type: ignore[attr-defined]
    n_qubits = {2: 1, 4: 2}.get(k)
    if n_qubits is None:
        return None
    psi = _stabiliser_states(n_qubits)
    target = np.asarray(env.target, dtype=np.complex128)  # type: ignore[attr-defined]
    idx = _comp_inputs(env)
    d = int(env.model.dim)
    ins = np.zeros((d, psi.shape[1]), dtype=np.complex128)
    ideal = np.zeros_like(ins)
    ins[idx] = psi
    ideal[idx] = target @ psi
    return ins, ideal


def _check_channel(r: _Replay, tol: float | None, limit: float) -> CheckResult:
    p = r.pulse
    env = r.make_env(p.n_samples, p.dt_ns)
    if not _is_gate(env):
        return CheckResult("quantum_channel", "n/a", details={"reason": "not a gate task"})
    d = int(env.model.dim)
    dense = d * d if env.model.is_open else d
    if dense > MAX_DENSE_DIM:
        reason = f"dense dimension {dense} exceeds MAX_DENSE_DIM = {MAX_DENSE_DIM}"
        return CheckResult("quantum_channel", "skip", details={"reason": reason})
    inputs = _design_inputs(env)
    if inputs is None:
        reason = "input states are defined for one- and two-qubit gates only"
        return CheckResult("quantum_channel", "skip", details={"reason": reason})
    ins, ideal = inputs
    state, obj = _run(env, p.samples)
    m = _result(state)
    from qenvs import gates

    # The env's map applied to each input through the env's own path.
    if env.model.is_open:
        env_out = np.stack(
            [
                np.asarray(gates.apply_superop(m, np.outer(k, k.conj())), dtype=np.complex128)
                for k in ins.T
            ]
        )
    else:
        out = m @ ins
        env_out = np.einsum("in,jn->nij", out, out.conj())
    direct = _evolve_inputs(env, p.samples, p.dt_ns, ins)
    if not (np.all(np.isfinite(direct)) and np.all(np.isfinite(env_out))):
        msg = "an input state evolved to non-finite values"
        raise FloatingPointError(msg)
    dist = np.asarray([_distance(a, b, "dm") for a, b in zip(env_out, direct, strict=True)])
    f_env = np.real(np.einsum("in,nij,jn->n", ideal.conj(), env_out, ideal))
    f_dir = np.real(np.einsum("in,nij,jn->n", ideal.conj(), direct, ideal))
    worst = int(np.argmax(dist))
    details = {
        "inputs": "stabiliser states" if ins.shape[1] == 60 else "Pauli eigenstates",
        "n_inputs": int(ins.shape[1]),
        "max_trace_distance": float(dist[worst]),
        "worst_input": worst,
        "max_state_fidelity_error": float(np.max(np.abs(f_env - f_dir))),
        "average_fidelity_inputs": float(np.mean(f_dir)),
        "fidelity_env": obj,
        "average_fidelity_error": abs(float(np.mean(f_dir)) - obj),
        "min_state_fidelity": float(np.min(f_dir)),
    }
    err = _worst(
        details["max_trace_distance"],
        details["max_state_fidelity_error"],
        details["average_fidelity_error"],
    )
    return _result_of("quantum_channel", err, tol, limit, details)


# --------------------------------------------------------------------------- independent model
@dataclasses.dataclass(frozen=True)
class _Page:
    """A task written from its model page with explicit matrices (index 1 = excited)."""

    drift: np.ndarray
    controls: tuple[np.ndarray, ...]
    jumps: tuple[np.ndarray, ...]
    target: np.ndarray  # ket (state transfer) or (k, k) gate on ``subspace``
    initial: np.ndarray | None = None  # ket, state transfer only
    subspace: tuple[int, ...] | None = None  # gate only
    source: str = ""


_SX = np.asarray([[0, 1], [1, 0]], dtype=np.complex128)
_SY = np.asarray([[0, -1j], [1j, 0]], dtype=np.complex128)
_SZ = np.asarray([[1, 0], [0, -1]], dtype=np.complex128)
_LOWER = np.asarray([[0, 1], [0, 0]], dtype=np.complex128)  # |0><1|, index 1 = excited


def _ladder(levels: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, levels, dtype=float)), 1).astype(np.complex128)


def _transmon_rates(t1_us: float | None, t2_us: float | None) -> tuple[float, float]:
    """``1/T1`` and ``1/T_phi = 1/T2 - 1/(2 T1)`` in 1/ns (model page of the transmon)."""
    g1 = 0.0 if t1_us is None else 1.0 / (1000.0 * t1_us)
    if t2_us is None:
        return g1, 0.0
    gphi = 1.0 / (1000.0 * t2_us) - 0.5 * g1
    return g1, gphi if gphi > 1e-12 * g1 else 0.0


def _transmon_jumps(low: np.ndarray, t1_us: float | None, t2_us: float | None) -> list:
    g1, gphi = _transmon_rates(t1_us, t2_us)
    n = low.conj().T @ low
    out = []
    if g1 > 0:
        out.append(math.sqrt(g1) * low)
    if gphi > 0:
        out.append(math.sqrt(2.0 * gphi) * n)
    return out


def _page_state_transfer(p: dict[str, Any], kw: dict[str, Any], duration: float) -> _Page:  # noqa: ARG001
    """``qubit/StateTransfer-v0``: H = (Delta/2) sigma_z + u sigma_x/2, |0> to |1>."""
    jumps = []
    if p["gamma1"] > 0:
        jumps.append(math.sqrt(p["gamma1"]) * _LOWER)
    if p["gamma_phi"] > 0:
        jumps.append(math.sqrt(p["gamma_phi"] / 2.0) * _SZ)
    return _Page(
        drift=0.5 * p["detuning"] * _SZ,
        controls=(0.5 * _SX,),
        jumps=tuple(jumps),
        initial=np.asarray([1, 0], dtype=np.complex128),
        target=np.asarray([0, 1], dtype=np.complex128),
        source="docs/models/qubit_battery.md (TwoLevel is its n_th = 0 case)",
    )


def _page_landau_zener(p: dict[str, Any], kw: dict[str, Any], duration: float) -> _Page:  # noqa: ARG001
    """``qubit/LandauZener-v0``: ground state at -eps0 to ground state at +eps0."""
    delta = p["delta"]
    eps0 = float(kw.get("epsilon0", 5.0))
    a = math.atan2(delta, eps0)
    _, vecs = np.linalg.eigh(0.5 * delta * _SX + 0.5 * eps0 * _SZ)
    controls = [0.5 * _SZ] + ([0.5 * _SY] if p["y_control"] else [])
    jumps = [math.sqrt(p["gamma_phi"] / 2.0) * _SZ] if p["gamma_phi"] > 0 else []
    return _Page(
        drift=0.5 * delta * _SX,
        controls=tuple(controls),
        jumps=tuple(jumps),
        initial=np.asarray([math.cos(a / 2.0), -math.sin(a / 2.0)], dtype=np.complex128),
        target=vecs[:, 0],
        source="docs/models/landau_zener.md",
    )


def _page_transmon(gate: np.ndarray) -> Callable[..., _Page]:
    def page(p: dict[str, Any], kw: dict[str, Any], duration: float) -> _Page:  # noqa: ARG001
        """Transmon gate in the drive frame (model page of the transmon).

        ``H = Delta n + (alpha/2) n(n-1) + (O_I/2)(a + a^dag) + (O_Q/2) i(a^dag - a)``.
        """
        a = _ladder(p["levels"])
        n = a.conj().T @ a
        eye = np.eye(p["levels"])
        delta = 2.0 * math.pi * p["detuning_ghz"]
        alpha = 2.0 * math.pi * p["anharmonicity_ghz"]
        return _Page(
            drift=delta * n + 0.5 * alpha * n @ (n - eye),
            controls=(0.5 * (a + a.conj().T), 0.5j * (a.conj().T - a)),
            jumps=tuple(_transmon_jumps(a, p["t1_us"], p["t2_us"])),
            target=gate,
            subspace=(0, 1),
            source="docs/models/transmon.md",
        )

    return page


def _page_cross_resonance(p: dict[str, Any], kw: dict[str, Any], duration: float) -> _Page:  # noqa: ARG001
    """``transmon/CRGate-v0``: two transmons in the target frame, ZX(pi/2) in the qubit frames."""
    levels = p["levels"]
    low, eye = _ladder(levels), np.eye(levels)
    a, b = np.kron(low, eye), np.kron(eye, low)
    nc, nt = a.conj().T @ a, b.conj().T @ b
    one = np.eye(levels * levels)
    two_pi = 2.0 * math.pi
    delta = two_pi * p["detuning_ghz"]
    drift = (
        delta * nc
        + 0.5 * two_pi * p["anharmonicity_c_ghz"] * nc @ (nc - one)
        + 0.5 * two_pi * p["anharmonicity_t_ghz"] * nt @ (nt - one)
        + two_pi * p["coupling_ghz"] * (a.conj().T @ b + a @ b.conj().T)
    )
    controls = (
        0.5 * (a + a.conj().T),
        0.5j * (a.conj().T - a),
        0.5 * (b + b.conj().T),
        0.5j * (b.conj().T - b),
    )
    jumps = _transmon_jumps(a, p["t1_c_us"], p["t2_c_us"]) + _transmon_jumps(
        b, p["t1_t_us"], p["t2_t_us"]
    )
    zx = math.cos(math.pi / 4) * np.eye(4) - 1j * math.sin(math.pi / 4) * np.kron(_SZ, _SX)
    # Qubit frames from the common frame: exp(+i Delta n_c T); the env holds D^dag ZX.
    frame = np.exp(1j * delta * duration * np.asarray([0.0, 0.0, 1.0, 1.0]))
    return _Page(
        drift=drift,
        controls=controls,
        jumps=tuple(jumps),
        target=np.diag(frame.conj()) @ zx,
        subspace=(0, 1, levels, levels + 1),
        source="docs/models/cross_resonance.md",
    )


#: Tasks with an independent model, written from the model page with explicit matrices.
PAGES: dict[str, Callable[..., _Page]] = {
    "qubit/StateTransfer-v0": _page_state_transfer,
    "qubit/LandauZener-v0": _page_landau_zener,
    "transmon/XGate-v0": _page_transmon(np.asarray([[0, 1], [1, 0]], dtype=np.complex128)),
    "transmon/SXGate-v0": _page_transmon(
        0.5 * np.asarray([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    ),
    "transmon/CRGate-v0": _page_cross_resonance,
}


def _page_replay(page: _Page, amplitudes: np.ndarray, dt: float, gate: bool) -> np.ndarray:
    """Exact piecewise-constant propagation in QuTiP (``liouvillian`` and ``Qobj.expm``)."""
    import qutip as qt

    h0 = qt.Qobj(page.drift)
    hk = [qt.Qobj(c) for c in page.controls]
    c_ops = [qt.Qobj(j) for j in page.jumps]
    d = page.drift.shape[0]
    if c_ops:
        if gate:
            x = qt.to_super(qt.qeye(d))
        else:
            x = qt.operator_to_vector(qt.ket2dm(qt.Qobj(page.initial.reshape(d, 1))))
    else:
        x = qt.qeye(d) if gate else qt.Qobj(page.initial.reshape(d, 1))
    for u in amplitudes:
        h = h0
        for uk, op in zip(u, hk, strict=True):
            h = h + float(uk) * op
        step = (qt.liouvillian(h, c_ops) * dt).expm() if c_ops else (-1j * dt * h).expm()
        x = step * x
    if c_ops and not gate:
        return qt.vector_to_operator(x).full()
    return x.full()


def _page_objective(page: _Page, result: np.ndarray, gate: bool, is_open: bool) -> float:
    """The task's objective computed from the page.

    State transfer: the state fidelity. Gates: the average of the state fidelities over a
    2-design of inputs, which equals the average gate fidelity, leakage included.
    """
    if not gate:
        t = page.target
        if is_open:
            return float(np.real(t.conj() @ result @ t))
        return float(abs(np.vdot(t, result.ravel())) ** 2)
    k = page.target.shape[0]
    psi = _stabiliser_states({2: 1, 4: 2}[k])
    d = page.drift.shape[0]
    idx = np.asarray(page.subspace)
    ins = np.zeros((d, psi.shape[1]), dtype=np.complex128)
    ideal = np.zeros_like(ins)
    ins[idx], ideal[idx] = psi, page.target @ psi
    fids = []
    for i in range(psi.shape[1]):
        if is_open:
            rho = (result @ np.outer(ins[:, i], ins[:, i].conj()).reshape(-1, order="F")).reshape(
                d, d, order="F"
            )
            fids.append(float(np.real(ideal[:, i].conj() @ rho @ ideal[:, i])))
        else:
            fids.append(float(abs(np.vdot(ideal[:, i], result @ ins[:, i])) ** 2))
    return float(np.mean(fids))


def _check_independent(
    r: _Replay, given: float | None, limit: float, precision: str
) -> CheckResult:
    try:
        import qutip as qt
    except ImportError:
        reason = "qutip is not installed (pip install 'qenvs[dev]'); never counted as a pass"
        return CheckResult("independent_model", "skip", details={"reason": reason})
    p = r.pulse
    env = r.make_env(p.n_samples, p.dt_ns)
    documented = make(r.task_id, **r.task_kwargs).model  # type: ignore[arg-type]
    params = _scalars(documented)
    page = PAGES[r.task_id](params, r.task_kwargs, p.n_samples * p.dt_ns)  # type: ignore[index]
    gate = page.subspace is not None
    d = page.drift.shape[0]
    is_open = bool(page.jumps)
    dense = d * d if is_open else d
    if dense > MAX_DENSE_DIM:
        reason = f"dense dimension {dense} exceeds MAX_DENSE_DIM = {MAX_DENSE_DIM}"
        return CheckResult("independent_model", "skip", details={"reason": reason})
    tol = given if given is not None else measured_tolerances(documented, precision)["solver"]
    state, obj = _run(env, p.samples)
    result = _result(state)
    ref = _page_replay(page, _applied_amplitudes(env, p.samples), p.dt_ns, gate)
    obj_ref = _page_objective(page, ref, gate, is_open)
    details: dict[str, Any] = {
        "page": page.source,
        "independent_method": f"QuTiP {qt.__version__}: liouvillian and Qobj.expm per sample",
        "objective_env": obj,
        "objective_independent": obj_ref,
        "objective_error": abs(obj - obj_ref),
        "tolerance_source": "given" if given is not None else "measured",
    }
    kind = _kind(env)
    page_kind = ("superop" if is_open else "unitary") if gate else ("dm" if is_open else "ket")
    if result.shape != ref.shape or kind != page_kind:
        reason = (
            f"the replayed model ({kind}, shape {result.shape}) and the task's page "
            f"({'open' if is_open else 'closed'}, shape {ref.shape}) differ"
        )
        return CheckResult("independent_model", "fail", 1.0, tol, {**details, "reason": reason})
    cols = _comp_columns(env) if gate else None
    details["distance"] = _distance(result, ref, kind, cols)
    err = _worst(details["distance"], details["objective_error"])
    return _result_of("independent_model", err, tol, limit, details)


# --------------------------------------------------------------------------- entry point
def _applicable(name: str, r: _Replay, bits: int | None) -> bool:
    if name == "recorded_value":
        v = r.pulse.metadata.get(r.objective)
        return isinstance(v, int | float) and not isinstance(v, bool)
    if name == "converter":
        return bits is not None
    if name == "truncation":
        return _truncation_implemented(r.base)
    if name == "quantum_channel":
        return _is_gate(r.base)
    if name == "independent_model":
        return r.task_id in PAGES
    return True


def _pending(r: _Replay) -> tuple[str, ...]:
    """Acceptance checks that apply to this pulse but are not implemented for its model or task.

    ``truncation`` for a model with a cut other than a transmon gate (the Dicke ``n_max``),
    ``independent_model`` for a task without a page in :data:`PAGES` (or without a task id).
    """
    out = []
    if _cut_name(r.base.model) is not None and not _truncation_implemented(r.base):
        out.append("truncation")
    if r.task_id not in PAGES:
        out.append("independent_model")
    return tuple(c for c in PENDING_ACCEPTANCE if c in out)


def _overall(results: Sequence[CheckResult], applicable: Sequence[str]) -> str:
    statuses = {c.status for c in results}
    if "error" in statuses:
        return "error"
    if "fail" in statuses:
        return "fail"
    run = {c.name for c in results if c.status in ("pass", "fail")}
    if any(name not in run for name in applicable):
        return "incomplete"
    return "pass"


def _finite(x: Any) -> tuple[Any, bool]:
    """``x`` with every non-finite float replaced by ``None``, and whether one was found."""
    if isinstance(x, float):
        return (x, False) if math.isfinite(x) else (None, True)
    if isinstance(x, dict):
        pairs = {k: _finite(v) for k, v in x.items()}
        return {k: v for k, (v, _) in pairs.items()}, any(f for _, f in pairs.values())
    if isinstance(x, list | tuple):
        items = [_finite(v) for v in x]
        return [v for v, _ in items], any(f for _, f in items)
    return x, False


def _scalars(obj: object) -> dict[str, Any]:
    """Scalar dataclass fields of ``obj`` (the model's parameters, the solver's settings)."""
    if not dataclasses.is_dataclass(obj):
        return {}
    out = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if v is None or isinstance(v, bool | int | float | str):
            out[f.name] = v
    return out


def verify_pulse(
    pulse: Pulse,
    env: Environment | None = None,
    *,
    bits: int | None = None,
    converter_tol: float = CONVERTER_TOL,
    checks: Sequence[str] | None = None,
    tolerances: Mapping[str, float] | None = None,
    accuracy_limit: float = ACCURACY_LIMIT,
) -> VerificationReport:
    """Replay ``pulse`` and verify it check by check.

    Args:
        pulse: the stored pulse. Its ``metadata['task_id']`` and ``metadata['task_kwargs']``
            rebuild the environment, with ``horizon`` and ``dt`` taken from the pulse.
        env: an unwrapped environment to replay on instead (for custom models); its
            ``horizon`` and ``dt`` are replaced in the same way.
        bits: converter resolution for the ``converter`` check (``None``: not applicable).
        converter_tol: largest objective loss after rounding that ``converter`` accepts.
        checks: names of the checks to run (default: all of :data:`CHECKS`). Running a
            subset gives the overall status ``incomplete`` at best.
        tolerances: tolerances for ``solver``, ``grid``, ``recorded_value`` and
            ``quantum_channel`` that replace the measured ones (needed for a model that was
            not measured). ``independent_model`` uses the ``solver`` one and ``truncation``
            takes the ``grid`` one as its numerical floor.
        accuracy_limit: largest tolerance a check may use and still pass; above it the check
            reports ``skip`` and advises float64.

    Returns:
        A :class:`VerificationReport`.

    Raises:
        ValueError: no task id and no env, a channel count that differs from the env's,
            an empty or unknown ``checks`` entry, or invalid ``bits``, ``converter_tol``,
            ``tolerances`` or ``accuracy_limit``.
        KeyError: an unknown task id.
    """
    if checks is None:
        selected = list(CHECKS)
    else:
        selected = list(checks)
        if not selected:
            msg = f"checks is empty; give at least one of {list(CHECKS)} or None for all"
            raise ValueError(msg)
        unknown = [c for c in selected if c not in CHECKS]
        if unknown:
            later = [c for c in unknown if c in NOT_IMPLEMENTED]
            note = f" ({later} are not implemented in this version)" if later else ""
            msg = f"unknown checks {unknown}{note}; known: {list(CHECKS)}"
            raise ValueError(msg)
    if bits is not None and (isinstance(bits, bool) or int(bits) != bits or not 2 <= bits <= 16):
        msg = f"bits must be an integer from 2 to 16, got {bits!r}"
        raise ValueError(msg)
    for name, value in (("converter_tol", converter_tol), ("accuracy_limit", accuracy_limit)):
        if not (math.isfinite(value) and value >= 0):
            msg = f"{name} must be a finite number >= 0, got {value!r}"
            raise ValueError(msg)
    given = dict(tolerances or {})
    for name, value in given.items():
        if name not in ("solver", "grid", "recorded_value", "quantum_channel"):
            msg = f"tolerances takes solver, grid, recorded_value and quantum_channel, got {name!r}"
            raise ValueError(msg)
        if not (math.isfinite(value) and value >= 0):
            msg = f"tolerances[{name!r}] must be a finite number >= 0, got {value!r}"
            raise ValueError(msg)

    r = _replay(pulse, env)
    prec = _precision()
    tol = measured_tolerances(r.base.model, prec)
    measured = _model_key(r.base.model) in TOLERANCES[prec]
    lim = accuracy_limit
    runners: dict[str, Callable[[], CheckResult]] = {
        "record": lambda: _check_record(r),
        "recorded_value": lambda: _check_recorded_value(r, tol, given.get("recorded_value"), lim),
        "bounds": lambda: _check_bounds(r),
        "solver": lambda: _check_solver(r, given.get("solver", tol["solver"]), lim),
        "grid": lambda: _check_grid(r, given.get("grid", tol["grid"]), lim),
        "truncation": lambda: _check_truncation(r, given.get("grid", tol["grid"]), lim),
        "quantum_channel": lambda: _check_channel(
            r, given.get("quantum_channel", tol["quantum_channel"]), lim
        ),
        "converter": lambda: _check_converter(r, bits, converter_tol),
        "independent_model": lambda: _check_independent(r, given.get("solver"), lim, prec),
    }
    pending = _pending(r)
    results: list[CheckResult] = []
    for name in CHECKS:
        if name not in selected or name in pending:
            continue
        t0 = time.perf_counter()
        try:
            res = runners[name]()
        except Exception as e:  # a failing check is reported in its result, not raised
            res = CheckResult(name, "error", details={"reason": f"{type(e).__name__}: {e}"})
        error, bad_error = _finite(res.error)
        details, bad_details = _finite(res.details)
        if bad_error or bad_details:
            details = {**details, "reason": "non-finite value in the measured results"}
            res = dataclasses.replace(res, status="error")
        res = dataclasses.replace(res, error=error, details=details)
        if (
            name in ("recorded_value", "solver", "grid", "quantum_channel")
            and res.tolerance is not None
            and "tolerance_source" not in res.details
        ):
            source = "given" if name in given else "measured" if measured else None
            res = dataclasses.replace(res, details={**res.details, "tolerance_source": source})
        results.append(dataclasses.replace(res, seconds=time.perf_counter() - t0))

    applicable = [c for c in CHECKS if _applicable(c, r, bits)]
    run = sum(1 for c in results if c.name in applicable and c.status in ("pass", "fail"))
    stage = _overall(results, applicable)
    overall = "incomplete" if stage == "pass" and pending else stage
    from scipy import __version__ as scipy_version

    from qenvs.validation.core import environment_info

    rec_prec = pulse.metadata.get("precision")
    return VerificationReport(
        status=overall,
        stage_status=stage,
        checks=tuple(results),
        coverage={"run": run, "applicable": len(applicable) + len(pending)},
        stage_coverage={"run": run, "applicable": len(applicable)},
        pending=pending,
        not_implemented=NOT_IMPLEMENTED,
        objective=r.objective,
        task_id=r.task_id,
        task_kwargs={**r.task_kwargs, "horizon": pulse.n_samples, "dt": pulse.dt_ns},
        env_override=not r.from_task,
        model={"class": type(r.base.model).__name__, "params": _scalars(r.base.model)},
        solver={
            "method": type(getattr(r.base, "method", None)).__name__,
            "settings": _scalars(getattr(r.base, "method", None)),
        },
        pulse={
            "n_samples": pulse.n_samples,
            "dt_ns": pulse.dt_ns,
            "channels": list(pulse.channels),
            "units": pulse.units,
            "sha256": hashlib.sha256(pulse.to_json().encode()).hexdigest(),
        },
        precision=_precision(),
        recorded_precision=rec_prec if rec_prec in ("float64", "float32") else None,
        accuracy_limit=float(accuracy_limit),
        tolerance_table=TOLERANCE_TABLE,
        environment={**environment_info(), "numpy": np.__version__, "scipy": scipy_version},
    )
