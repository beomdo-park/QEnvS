"""Independent verification of a stored control pulse (design: docs/design/pulse-verification.md).

:func:`verify_pulse` replays a :class:`~qenvs.pulses.Pulse` and reports, per check, the
measured error, the tolerance and a status. A passing report means the stored pulse is
reproduced and its result does not depend on the numerics or the representation that the
checks cover; it does not mean the pulse is good (a pulse with fidelity 0.5 that replays
exactly passes).

Checks of this version: ``record``, ``recorded_value``, ``bounds``, ``solver``, ``grid`` and
``converter``. ``truncation``, ``quantum_channel``, ``robustness`` and ``independent_model``
are listed in the report as not implemented yet, and never counted as passed.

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
from collections.abc import Callable, Sequence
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

STATUSES: tuple[str, ...] = ("pass", "fail", "skip", "n/a", "info", "error")

#: Exit codes of ``qenvs verify-pulse`` by overall status. 1 is an invalid input reported by
#: qenvs and 2 an argparse usage error, as for the other commands.
EXIT_CODES: dict[str, int] = {"pass": 0, "fail": 3, "error": 3, "incomplete": 4}

#: Default largest objective loss accepted by ``converter`` (an error budget of the order of a
#: good single-qubit gate); set ``converter_tol`` to the budget of the experiment.
CONVERTER_TOL = 1e-4

#: Largest dimension propagated densely by ``solver``: the Hilbert dimension for closed
#: models, the Liouville dimension (``d**2``) for open ones. Above it the check is skipped.
#: One dense complex expm of dimension 1024 took 0.56 s and 17 MB on 4 CPU cores (2048: 4.1 s).
MAX_DENSE_DIM = 1024

#: Relative excess over the amplitude bound that ``bounds`` ignores: float32 rounding (a float32
#: optimiser stores ``float32(0.1 pi)``, 2.8e-8 above the float64 bound) and unit conversions.
BOUND_RTOL = float(np.finfo(np.float32).eps)

#: Relative tolerance on time steps compared by ``record`` (as in ``Pulse.resample``).
DT_RTOL = 1e-9

# Tolerances by precision and model (``Model`` closed, ``Model:open`` with dissipation), measured
# for every registered task at its default kwargs and with dissipation switched on, on five
# pulses each: the reference pulse (a constant pulse at 0.3 of the bound for the Dicke tasks,
# which have none), three uniform random pulses inside the bound and one of them padded by half
# its length. Each value is ten times the largest measured error, rounded up to 1, 2 or 5 times a
# power of ten, and at least 1e-10 (float64) or 1e-5 (float32). ``recorded_value`` covers a value
# recorded in the other precision (the largest float32 against float64 difference of the
# objective). The measured errors are listed in the design's implementation notes. A model that
# was not measured gets the largest value of its precision ("*"), and the check says so.
TOLERANCES: dict[str, dict[str, dict[str, float]]] = {
    "float64": {
        "DickeBattery": {"recorded_value": 1e-5, "solver": 2e-5, "grid": 5e-5},
        "DickeBattery:open": {"recorded_value": 2e-6, "solver": 5e-5, "grid": 5e-5},
        "DickeBatteryLocal:open": {"recorded_value": 1e-5, "solver": 5e-5, "grid": 1e-10},
        "LambdaSystem": {"recorded_value": 1e-5, "solver": 5e-9, "grid": 5e-9},
        "LambdaSystem:open": {"recorded_value": 1e-5, "solver": 5e-8, "grid": 5e-8},
        "LandauZener": {"recorded_value": 2e-5, "solver": 1e-5, "grid": 1e-5},
        "LandauZener:open": {"recorded_value": 5e-6, "solver": 5e-5, "grid": 5e-5},
        "QubitBattery": {"recorded_value": 5e-6, "solver": 1e-10, "grid": 1e-10},
        "QubitBattery:open": {"recorded_value": 1e-6, "solver": 2e-9, "grid": 2e-9},
        "Transmon": {"recorded_value": 1e-5, "solver": 1e-10, "grid": 1e-10},
        "Transmon:open": {"recorded_value": 1e-5, "solver": 1e-10, "grid": 1e-10},
        "TwoLevel": {"recorded_value": 5e-6, "solver": 1e-10, "grid": 1e-10},
        "TwoLevel:open": {"recorded_value": 1e-6, "solver": 2e-9, "grid": 2e-9},
        "TwoTransmon": {"recorded_value": 5e-3, "solver": 1e-10, "grid": 1e-10},
        "TwoTransmon:open": {"recorded_value": 5e-4, "solver": 1e-10, "grid": 1e-10},
        "*": {"recorded_value": 5e-3, "solver": 5e-5, "grid": 5e-5},
    },
    "float32": {
        "DickeBattery": {"recorded_value": 1e-5, "solver": 5e-5, "grid": 5e-5},
        "DickeBattery:open": {"recorded_value": 1e-5, "solver": 5e-5, "grid": 5e-5},
        "DickeBatteryLocal:open": {"recorded_value": 1e-5, "solver": 1e-1, "grid": 5e-5},
        "LambdaSystem": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "LambdaSystem:open": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "LandauZener": {"recorded_value": 2e-5, "solver": 1e-5, "grid": 1e-5},
        "LandauZener:open": {"recorded_value": 1e-5, "solver": 5e-5, "grid": 5e-5},
        "QubitBattery": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "QubitBattery:open": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "Transmon": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 5e-5},
        "Transmon:open": {"recorded_value": 1e-5, "solver": 5e-5, "grid": 5e-5},
        "TwoLevel": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "TwoLevel:open": {"recorded_value": 1e-5, "solver": 1e-5, "grid": 1e-5},
        "TwoTransmon": {"recorded_value": 5e-3, "solver": 5e-3, "grid": 5e-5},
        "TwoTransmon:open": {"recorded_value": 5e-4, "solver": 1e-1, "grid": 2e-4},
        "*": {"recorded_value": 5e-3, "solver": 1e-1, "grid": 2e-4},
    },
}


def tolerances(model: object, precision: str | None = None) -> tuple[dict[str, float], bool]:
    """Tolerances for ``model`` (an instance or a key of :data:`TOLERANCES`).

    Returns the tolerances and whether they were measured for this model.
    """
    if isinstance(model, str):
        name = model
    else:
        name = type(model).__name__ + (":open" if model.is_open else "")  # type: ignore[attr-defined]
    table = TOLERANCES[precision or _precision()]
    return (table[name], True) if name in table else (table["*"], False)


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
        status: overall status: ``error`` if a check errored, else ``fail`` if one failed,
            else ``incomplete`` if an applicable check was skipped or not selected, else
            ``pass``.
        checks: one :class:`CheckResult` per selected check, in the order of :data:`CHECKS`.
        coverage: ``{"run": r, "applicable": a}`` over the applicable checks of this version.
        not_implemented: checks of the design that this version does not have.
        objective: name of the compared objective (``fidelity``, ``energy``, ``ergotropy``).
        task_id: the pulse's task id (``None`` if the pulse has none).
        task_kwargs: the kwargs the replay of the whole pulse was made with.
        pulse: ``n_samples``, ``dt_ns``, ``channels``, ``units`` and ``sha256`` of the pulse.
        precision: ``float64`` or ``float32`` (JAX x64 flag).
        environment: package versions and backend.
        schema: report schema version.
    """

    status: str
    checks: tuple[CheckResult, ...]
    coverage: dict[str, int]
    not_implemented: tuple[str, ...]
    objective: str
    task_id: str | None
    task_kwargs: dict[str, Any]
    pulse: dict[str, Any]
    precision: str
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
    unpadded = meta.get("unpadded_n_samples", pulse.n_samples)
    if not isinstance(unpadded, int) or isinstance(unpadded, bool):
        unpadded = pulse.n_samples
    return _Replay(
        pulse=pulse,
        base=base,
        task_id=task_id if isinstance(task_id, str) else None,
        task_kwargs=kwargs,
        make_env=make_env,
        objective=_objective_name(base),
        unpadded=unpadded,
        from_task=env is None,
    )


def _run(env: Environment, samples: np.ndarray) -> tuple[EnvState, float]:
    """Replay ``samples`` through ``env``; return the final state and the objective."""
    state, _ = env.rollout(jnp.asarray(samples))
    return state, float(env.info(state)[_objective_name(env)])


def _matrix(x: Any) -> np.ndarray:
    to_jax = getattr(x, "to_jax", None)
    return np.asarray(to_jax() if to_jax is not None else x, dtype=np.complex128)


def _result(state: EnvState) -> np.ndarray:
    """The physical result of a replay: state (ket or density matrix) or map."""
    return _matrix(state.qstate)


def _comp_columns(env: Environment) -> np.ndarray:
    """Columns of the map that act on computational inputs (``|i><j|`` for a superoperator)."""
    d = int(env.model.dim)
    sub = getattr(env, "subspace", None)
    idx = np.asarray(sub if sub is not None else range(int(env.target.shape[0])))
    if env.model.is_open:
        return (idx[:, None] + d * idx[None, :]).reshape(-1)
    return idx


def _distance(a: np.ndarray, b: np.ndarray, kind: str, cols: np.ndarray | None = None) -> float:
    """Distance between two physical results of the same kind (see the design's table).

    Maps are compared on the columns of computational inputs (``cols``), with every output
    row, leakage included: a gate is defined on those inputs only.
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
    (``envs/state_transfer.py`` and ``envs/battery.py``); the independent path replays the same
    amplitudes, so the comparison measures the integration and not that rounding.
    """
    from qenvs.envs.battery import BatteryCharging
    from qenvs.envs.state_transfer import StateTransfer

    bound = float(env.action_bound)
    x = np.asarray(samples, dtype=np.float64)
    if isinstance(env, StateTransfer | BatteryCharging):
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


# --------------------------------------------------------------------------- checks
def _check_record(r: _Replay) -> CheckResult:
    p, base, meta = r.pulse, r.base, r.pulse.metadata
    problems: list[str] = []
    factor, from_dt = 1, p.dt_ns
    resampled = meta.get("resampled")
    if resampled is not None:
        try:
            factor, from_dt = int(resampled["factor"]), float(resampled["from_dt_ns"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"metadata['resampled'] is malformed: {resampled!r}")
        else:
            if abs(p.dt_ns * factor - from_dt) > DT_RTOL * from_dt:
                problems.append(
                    f"dt_ns * resampled factor = {p.dt_ns * factor!r} differs from "
                    f"from_dt_ns = {from_dt!r}"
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
        what = "unpadded_n_samples" if "unpadded_n_samples" in meta else "n_samples"
        problems.append(
            f"{what} = {r.unpadded} but the task's horizon {task_h} times the "
            f"resampling factor {factor} is {task_h * factor}"
        )
    if r.unpadded > p.n_samples:
        problems.append(f"unpadded_n_samples = {r.unpadded} exceeds n_samples = {p.n_samples}")
    tail = p.samples[min(r.unpadded, p.n_samples) :]
    if tail.size and np.any(tail != 0.0):
        problems.append(f"the padded tail ({len(tail)} samples) is not zero")
    task_units = None
    if r.task_id is not None:
        task_units = _task_units(r.task_id)[0]
        if p.units != task_units:
            problems.append(f"units are {p.units!r} but the task's are {task_units!r}")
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
    }
    return CheckResult("record", "fail" if problems else "pass", float(len(problems)), 0.0, details)


def _check_recorded_value(r: _Replay, tol: float) -> CheckResult:
    recorded = r.pulse.metadata.get(r.objective)
    if not isinstance(recorded, int | float) or isinstance(recorded, bool):
        return CheckResult(
            "recorded_value",
            "n/a",
            details={"reason": f"no numeric metadata[{r.objective!r}] to compare with"},
        )
    p = r.pulse
    n_u = min(r.unpadded, p.n_samples)
    _, replayed = _run(r.make_env(n_u, p.dt_ns), p.samples[:n_u])
    err = abs(replayed - float(recorded))
    details: dict[str, Any] = {
        "recorded": float(recorded),
        "replayed_unpadded": replayed,
        "compared_samples": n_u,
    }
    if n_u < p.n_samples:
        _, padded = _run(r.make_env(p.n_samples, p.dt_ns), p.samples)
        details["replayed_padded"] = padded
    status = "pass" if err <= tol else "fail"
    return CheckResult("recorded_value", status, err, tol, details)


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


def _check_solver(r: _Replay, tol: float) -> CheckResult:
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
    cols = _comp_columns(env) if kind in ("unitary", "superop") else None
    dist = _distance(_result(state), ref, kind, cols)
    obj_ref = _info_of(env, state, ref)
    err = _worst(dist, abs(obj - obj_ref))
    details = {
        "result": kind,
        "distance": dist,
        "objective_env": obj,
        "objective_independent": obj_ref,
        "env_method": type(getattr(env, "method", None)).__name__,
        "independent_method": "scipy.linalg.expm per sample, complex128",
        "max_amplitude_rounding": rounding,
        "dense_dimension": dense,
    }
    return CheckResult("solver", "pass" if err <= tol else "fail", err, tol, details)


def _check_grid(r: _Replay, tol: float) -> CheckResult:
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
        per[f"{k}x"] = {"distance": dist, "objective": obj_k}
        err = _worst(err, dist, abs(obj_k - obj))
    details = {"result": kind, "objective": obj, "refined": per}
    return CheckResult("grid", "pass" if err <= tol else "fail", err, tol, details)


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
    details = {
        "bits": int(bits),
        "bound": bound,
        "objective": obj,
        "objective_quantized": obj_q,
        "on_levels": bool(np.all(q == clipped)),
        "max_rounding": float(np.max(np.abs(q - clipped), initial=0.0)),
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


def verify_pulse(
    pulse: Pulse,
    env: Environment | None = None,
    *,
    bits: int | None = None,
    converter_tol: float = CONVERTER_TOL,
    checks: Sequence[str] | None = None,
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

    Returns:
        A :class:`VerificationReport`.

    Raises:
        ValueError: no task id and no env, a channel count that differs from the env's,
            an empty or unknown ``checks`` entry, or invalid ``bits`` or ``converter_tol``.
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
    if not (math.isfinite(converter_tol) and converter_tol >= 0):
        msg = f"converter_tol must be a finite number >= 0, got {converter_tol!r}"
        raise ValueError(msg)

    r = _replay(pulse, env)
    tol, measured = tolerances(r.base.model)
    runners: dict[str, Callable[[], CheckResult]] = {
        "record": lambda: _check_record(r),
        "recorded_value": lambda: _check_recorded_value(r, tol["recorded_value"]),
        "bounds": lambda: _check_bounds(r),
        "solver": lambda: _check_solver(r, tol["solver"]),
        "grid": lambda: _check_grid(r, tol["grid"]),
        "converter": lambda: _check_converter(r, bits, converter_tol),
    }
    results: list[CheckResult] = []
    for name in CHECKS:
        if name not in selected:
            continue
        t0 = time.perf_counter()
        try:
            res = runners[name]()
            if res.error is not None and not math.isfinite(res.error):
                res = dataclasses.replace(
                    res, status="error", details={**res.details, "reason": "non-finite error"}
                )
        except Exception as e:  # a failing check is reported in its result, not raised
            res = CheckResult(name, "error", details={"reason": f"{type(e).__name__}: {e}"})
        if res.tolerance is not None and name in tol and not measured:
            res = dataclasses.replace(
                res,
                details={**res.details, "tolerance_source": "default: model not measured"},
            )
        results.append(dataclasses.replace(res, seconds=time.perf_counter() - t0))

    applicable = [c for c in CHECKS if _applicable(c, r, bits)]
    run = sum(1 for c in results if c.name in applicable and c.status in ("pass", "fail"))
    from qenvs.validation.core import environment_info

    return VerificationReport(
        status=_overall(results, applicable),
        checks=tuple(results),
        coverage={"run": run, "applicable": len(applicable)},
        not_implemented=NOT_IMPLEMENTED,
        objective=r.objective,
        task_id=r.task_id,
        task_kwargs={**r.task_kwargs, "horizon": pulse.n_samples, "dt": pulse.dt_ns},
        pulse={
            "n_samples": pulse.n_samples,
            "dt_ns": pulse.dt_ns,
            "channels": list(pulse.channels),
            "units": pulse.units,
            "sha256": hashlib.sha256(pulse.to_json().encode()).hexdigest(),
        },
        precision=_precision(),
        environment=environment_info(),
    )
