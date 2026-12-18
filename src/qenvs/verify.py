"""Independent verification of a stored control pulse (design: docs/design/pulse-verification.md).

:func:`verify_pulse` replays a :class:`~qenvs.pulses.Pulse` and reports, per check, the
measured error, the tolerance and a status. A passing report means the stored pulse is
reproduced and its result does not depend on the numerics or the representation that the
checks cover; it does not mean the pulse is good (a pulse with fidelity 0.5 that replays
exactly passes).

Checks of this version: ``record``, ``recorded_value``, ``bounds``, ``solver``, ``grid`` and
``converter``. ``truncation``, ``quantum_channel``, ``robustness`` and ``independent_model``
are listed in the report as not implemented yet. The acceptance checks among them that apply
to the pulse are listed as pending, and the overall status stays ``incomplete`` while any is
pending; ``stage_status`` gives the verdict of the implemented checks alone.

The ``solver`` check propagates the pulse a second time without dynamiqs: one
``scipy.linalg.expm`` per sample in double precision, from the model's ``drift()``,
``controls()`` and ``jump_ops()``. Every registered env holds the controls constant over a
sample, so this product of exponentials is exact. Open models use the Lindblad generator in
the column-stacking convention of :mod:`qenvs.gates` (``vec(rho)[i + d j] = rho[i, j]``)::

    L = -i (I kron H - H^T kron I)
        + sum_k [conj(L_k) kron L_k - (1/2) I kron L_k^dag L_k - (1/2) (L_k^dag L_k)^T kron I]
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
CHECKS: tuple[str, ...] = ("record", "recorded_value", "bounds", "solver", "grid", "converter")

#: Checks of the design that this version does not implement yet (never counted as passed).
NOT_IMPLEMENTED: tuple[str, ...] = (
    "truncation",
    "quantum_channel",
    "robustness",
    "independent_model",
)

#: Acceptance checks of the design that this version does not implement yet (``robustness``
#: is reported without a tolerance and is not one). Applicable ones are listed as pending.
PENDING_ACCEPTANCE: tuple[str, ...] = ("truncation", "quantum_channel", "independent_model")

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
TOLERANCE_TABLE = "2026-12-18"

# Numerical tolerances of ``solver`` and ``grid`` by precision and model (``Model`` closed,
# ``Model:open`` with dissipation), measured for every registered task at its default kwargs and
# with dissipation switched on, on eleven pulses each: the reference pulse (a constant pulse at
# 0.3 of the bound for the Dicke tasks, which have none), three uniform random pulses inside the
# bound, one of them padded by half its length, zero, the full bound, bang-bang, a one-sample
# spike and asymmetric channels. Each value is ten times the largest measured error, rounded up
# to 1, 2 or 5 times a power of ten, and at least 1e-10 (float64) or 1e-5 (float32). The
# measured errors, and a check on other pulses, are in the design's implementation notes;
# ``scripts/verify_tolerances.py`` repeats the measurement. ``None``: not measured (the local
# Dicke battery has no jump-operator list for ``solver``). A model without an entry gets no
# tolerance: its checks report the measured error as ``info`` unless the caller gives
# ``tolerances``.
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
        "Transmon": {"solver": 1e-10, "grid": 1e-10},
        "Transmon:open": {"solver": 1e-10, "grid": 1e-10},
        "TwoLevel": {"solver": 5e-10, "grid": 5e-10},
        "TwoLevel:open": {"solver": 1e-8, "grid": 1e-8},
        "TwoTransmon": {"solver": 1e-10, "grid": 1e-10},
        "TwoTransmon:open": {"solver": 1e-10, "grid": 1e-10},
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
        "Transmon": {"solver": 1e-5, "grid": 5e-5},
        "Transmon:open": {"solver": 5e-5, "grid": 1e-4},
        "TwoLevel": {"solver": 1e-5, "grid": 2e-5},
        "TwoLevel:open": {"solver": 1e-5, "grid": 1e-5},
        "TwoTransmon": {"solver": 5e-3, "grid": 1e-4},
        "TwoTransmon:open": {"solver": 1e-1, "grid": 2e-4},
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

    Returns ``solver``, ``grid``, ``recorded_value`` (same precision) and
    ``recorded_value_cross`` (other precision); ``None`` where nothing was measured.
    """
    key = model if isinstance(model, str) else _model_key(model)
    row = TOLERANCES[precision or _precision()].get(key, {})
    grid = row.get("grid")
    cross = CROSS_PRECISION.get(key)
    return {
        "solver": row.get("solver"),
        "grid": grid,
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


def _propagate(env: Environment, samples: np.ndarray, dt: float) -> np.ndarray:
    """Exact piecewise-constant propagation with SciPy, sharing no code with dynamiqs."""
    from scipy.linalg import expm

    model = env.model
    h0 = _matrix(model.drift())
    hk = [_matrix(c) for c in model.controls()]
    jumps = [_matrix(j) for j in model.jump_ops()]
    d = h0.shape[0]
    is_gate = hasattr(env, "map_dim")
    if jumps:
        if is_gate:
            x = np.eye(d * d, dtype=np.complex128)
        else:
            rho = _matrix(model.initial_state())
            rho = rho @ rho.conj().T if rho.shape[1] == 1 else rho
            x = rho.reshape(-1, order="F")
    else:
        x = (
            np.eye(d, dtype=np.complex128)
            if is_gate
            else _matrix(model.initial_state()).reshape(-1)
        )
    for u in _applied_amplitudes(env, samples):
        h = h0 + sum((float(uk) * hc for uk, hc in zip(u, hk, strict=True)), np.zeros_like(h0))
        step = expm(_liouvillian(h, jumps) * dt) if jumps else expm(-1j * h * dt)
        x = step @ x
    if jumps and not is_gate:
        return x.reshape(d, d, order="F")
    return x if is_gate else x.reshape(d, 1)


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


# --------------------------------------------------------------------------- entry point
def _applicable(name: str, r: _Replay, bits: int | None) -> bool:
    if name == "recorded_value":
        v = r.pulse.metadata.get(r.objective)
        return isinstance(v, int | float) and not isinstance(v, bool)
    if name == "converter":
        return bits is not None
    return True


def _pending(r: _Replay) -> tuple[str, ...]:
    """Acceptance checks of the design that apply to this pulse and are not implemented."""
    fields = {f.name for f in dataclasses.fields(r.base.model)}
    out = []
    if fields & {"levels", "n_max"}:
        out.append("truncation")
    if hasattr(r.base, "map_dim"):
        out.append("quantum_channel")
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
        tolerances: tolerances for ``solver``, ``grid`` and ``recorded_value`` that replace the
            measured ones (needed for a model that was not measured).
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
        if name not in ("solver", "grid", "recorded_value"):
            msg = f"tolerances takes solver, grid and recorded_value, got {name!r}"
            raise ValueError(msg)
        if not (math.isfinite(value) and value >= 0):
            msg = f"tolerances[{name!r}] must be a finite number >= 0, got {value!r}"
            raise ValueError(msg)

    r = _replay(pulse, env)
    tol = measured_tolerances(r.base.model)
    measured = _model_key(r.base.model) in TOLERANCES[_precision()]
    lim = accuracy_limit
    runners: dict[str, Callable[[], CheckResult]] = {
        "record": lambda: _check_record(r),
        "recorded_value": lambda: _check_recorded_value(r, tol, given.get("recorded_value"), lim),
        "bounds": lambda: _check_bounds(r),
        "solver": lambda: _check_solver(r, given.get("solver", tol["solver"]), lim),
        "grid": lambda: _check_grid(r, given.get("grid", tol["grid"]), lim),
        "converter": lambda: _check_converter(r, bits, converter_tol),
    }
    results: list[CheckResult] = []
    for name in CHECKS:
        if name not in selected:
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
        if name in ("recorded_value", "solver", "grid") and res.tolerance is not None:
            source = "given" if name in given else "measured" if measured else None
            res = dataclasses.replace(res, details={**res.details, "tolerance_source": source})
        results.append(dataclasses.replace(res, seconds=time.perf_counter() - t0))

    applicable = [c for c in CHECKS if _applicable(c, r, bits)]
    pending = _pending(r)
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
