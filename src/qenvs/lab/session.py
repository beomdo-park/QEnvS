"""Lab sessions: one recorded experiment that a person and an agent edit together.

A session is a directory::

    state.json      the current experiment: task, task kwargs, pulse, revision
    journal.jsonl   append-only history, one event per edit, run, hypothesis or note
    runs/<id>.json  the full result of every run, sweep, optimisation and sensitivity

Both sides call the same operations (:class:`Lab` methods). The local view sends them with
``actor="human"``, the MCP server with ``actor="agent"``. Every operation validates its input
before it changes anything, takes a file lock, bumps the revision, writes one journal event and
returns a JSON-serialisable dict, so the person and the agent always see the same state.

Rules that keep the record honest:

* Every number reported by an operation is stored in a run file and has a run id. Hypothesis
  verdicts are computed from run files by :meth:`Lab.test`, never written by an actor.
* Every run repeats the final simulation with a second solver and reports the difference
  (``check.solver_agreement``) next to the result.
* ``status(since=revision)`` lists what the other actor did since that revision, so an agent sees
  the person's edits and disputes without a chat message.

The physics comes from the registered tasks (``qenvs list``); a session never runs code that an
actor sends.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np

from qenvs.envs.gate import GateControl
from qenvs.registry import make, registry
from qenvs.validation.core import environment_info

SCHEMA = "qenvs.lab/v1"
ACTORS = ("human", "agent")
DEFAULT_TASK = "transmon/XGate-v0"
#: Largest number of points in one sweep and steps in one optimisation (compute budget).
SWEEP_MAX = 41
OPTIMIZE_MAX_STEPS = 2000
#: Relations a hypothesis prediction may use.
RELATIONS = ("<", "<=", ">", ">=")
TRENDS = ("increasing", "decreasing")
PULSE_SHAPES = ("reference", "zero", "gaussian", "scale", "samples")
#: Kwargs a sweep may not change: they change the shape of the pulse.
STRUCTURAL_KWARGS = ("horizon",)


class LabError(ValueError):
    """An operation was refused; nothing was changed. The message says what to fix."""


# ----------------------------------------------------------------------------- helpers
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _jsonable_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if not isinstance(k, str):
            msg = f"kwarg names must be strings, got {k!r}"
            raise LabError(msg)
        if v is None or isinstance(v, bool | int | str):
            out[k] = v
        elif isinstance(v, float):
            if not math.isfinite(v):
                msg = f"kwarg {k!r} must be finite, got {v!r}"
                raise LabError(msg)
            out[k] = v
        else:
            msg = f"kwarg {k!r} must be a number, string, bool or null, got {type(v).__name__}"
            raise LabError(msg)
    return out


def _floats(x: Any) -> Any:
    """Plain floats (and lists of them) for JSON."""
    a = np.asarray(x, dtype=np.float64)
    return float(a) if a.ndim == 0 else a.tolist()


def _x64() -> bool:
    return bool(jax.config.jax_enable_x64)


def _solver_tolerance() -> float:
    """Agreement expected between two solvers: float64 resolves 1e-8, float32 about 1e-5."""
    return 1e-8 if _x64() else 1e-4


def _second_method(env: Any) -> Any:
    """A solver different from the task's own, for the agreement check of every run."""
    if isinstance(env.method, dq.method.Expm):
        return dq.method.Tsit5(rtol=1e-10, atol=1e-12)
    return dq.method.Expm()


def _final_info(env: Any, actions: jax.Array) -> dict[str, float]:
    state, _ = env.rollout(actions)
    return {k: float(v) for k, v in env.info(state).items()}


def _trajectory(env: Any, actions: jax.Array) -> dict[str, list[float]]:
    """Diagnostics after every control step (``info`` of each step), plus the initial values."""
    state, ts0 = env.reset(jax.random.PRNGKey(0))

    def body(s: Any, a: jax.Array) -> tuple[Any, dict[str, jax.Array]]:
        s, ts = env.step(s, a)
        return s, ts.info

    _, infos = jax.lax.scan(body, state, actions)
    out = {k: [float(ts0.info[k]), *_floats(v)] for k, v in infos.items()}
    out["t"] = [float(k * env.dt) for k in range(env.horizon + 1)]
    return out


def _objective(env: Any, actions: jax.Array) -> jax.Array:
    state, _ = env.rollout(actions)
    return env.info(state)["fidelity"]


class _Adam:
    """Plain Adam on an array (optax is not a core dependency)."""

    def __init__(self, lr: float) -> None:
        self.lr, self.k = lr, 0
        self.m: jax.Array | None = None
        self.v: jax.Array | None = None

    def step(self, x: jax.Array, g: jax.Array) -> jax.Array:
        self.k += 1
        self.m = g if self.m is None else 0.9 * self.m + 0.1 * g
        self.v = g * g if self.v is None else 0.999 * self.v + 0.001 * g * g
        mh = self.m / (1 - 0.9**self.k)
        vh = self.v / (1 - 0.999**self.k)
        return x + self.lr * mh / (jnp.sqrt(vh) + 1e-12)  # ascent


# ----------------------------------------------------------------------------- the session
class Lab:
    """A session directory. Create with :meth:`create`, reopen with :meth:`open`."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        if not (self.path / "state.json").is_file():
            msg = f"{self.path} is not a lab session (no state.json); create one with Lab.create"
            raise LabError(msg)

    # ------------------------------------------------------------------ files and locking
    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        task: str = DEFAULT_TASK,
        kwargs: Mapping[str, Any] | None = None,
    ) -> Lab:
        """Create a session for ``task`` with the task's reference pulse (or zeros)."""
        p = Path(path)
        if (p / "state.json").exists():
            msg = f"{p} already holds a lab session; open it with Lab.open"
            raise LabError(msg)
        kw = _jsonable_kwargs(kwargs or {})
        env = cls._make(task, kw)
        (p / "runs").mkdir(parents=True, exist_ok=True)
        pulse, source = cls._reference_or_zero(task, env)
        state = {
            "schema": SCHEMA,
            "revision": 0,
            "task": task,
            "kwargs": kw,
            "pulse": {"samples": pulse, "source": source},
            "hypotheses": [],
            "next_run": 1,
        }
        cls._atomic_write(p / "state.json", state)
        (p / "journal.jsonl").touch()
        lab = cls(p)
        with lab._locked() as st:
            lab._event(st, "human", "create", {"task": task, "kwargs": kw}, f"session for {task}")
        return lab

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Lab:
        """Open an existing session."""
        return cls(path)

    @staticmethod
    def _atomic_write(path: Path, obj: object) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(path)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        """Exclusive access: read the state, let the caller change it, write it back."""
        with (self.path / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = json.loads((self.path / "state.json").read_text())
                before = json.dumps(state, sort_keys=True)
                yield state
                if json.dumps(state, sort_keys=True) != before:
                    self._atomic_write(self.path / "state.json", state)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        return json.loads((self.path / "state.json").read_text())

    def _event(
        self,
        state: dict[str, Any],
        actor: str,
        op: str,
        args: Mapping[str, Any],
        summary: str,
        run: str | None = None,
    ) -> dict[str, Any]:
        state["revision"] += 1
        ev = {
            "revision": state["revision"],
            "time": _now(),
            "actor": actor,
            "op": op,
            "args": dict(args),
            "summary": summary,
            "run": run,
            "state_hash": self._state_hash(state),
        }
        with (self.path / "journal.jsonl").open("a") as f:
            f.write(json.dumps(ev) + "\n")
        return ev

    @staticmethod
    def _state_hash(state: Mapping[str, Any]) -> str:
        core = {k: state[k] for k in ("task", "kwargs", "pulse")}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]

    def journal(self, since: int = 0) -> list[dict[str, Any]]:
        """Journal events with a revision above ``since``."""
        out = []
        with (self.path / "journal.jsonl").open() as f:
            for line in f:
                ev = json.loads(line)
                if ev["revision"] > since:
                    out.append(ev)
        return out

    def run_record(self, run_id: str) -> dict[str, Any]:
        """The stored result of a run, sweep, optimisation or sensitivity."""
        f = self.path / "runs" / f"{run_id}.json"
        if not f.is_file() or "/" in run_id or ".." in run_id:
            msg = f"no run {run_id!r} in this session"
            raise LabError(msg)
        return json.loads(f.read_text())

    def _new_run(self, state: dict[str, Any], prefix: str, record: dict[str, Any]) -> str:
        run_id = f"{prefix}{state['next_run']:04d}"
        state["next_run"] += 1
        record = {
            "id": run_id,
            "time": _now(),
            "task": state["task"],
            "kwargs": state["kwargs"],
            "pulse": state["pulse"],
            "state_hash": self._state_hash(state),
            "provenance": environment_info(),
            **record,
        }
        self._atomic_write(self.path / "runs" / f"{run_id}.json", record)
        return run_id

    # ------------------------------------------------------------------ environments
    @staticmethod
    def _make(task: str, kwargs: Mapping[str, Any]) -> Any:
        if task not in registry:
            msg = f"unknown task {task!r}; known: {sorted(registry)}"
            raise LabError(msg)
        try:
            return make(task, **kwargs)
        except (TypeError, ValueError) as e:
            msg = f"task {task!r} refused kwargs {dict(kwargs)!r}: {e}"
            raise LabError(msg) from e

    @staticmethod
    def _reference_or_zero(task: str, env: Any) -> tuple[list[list[float]], str]:
        ref = registry[task].reference
        if ref is not None:
            a = np.clip(np.asarray(ref(env), dtype=np.float64), -env.action_bound, env.action_bound)
            return a.tolist(), "reference"
        return np.zeros((env.horizon, env.action_dim)).tolist(), "zero"

    def _env(self, state: Mapping[str, Any], **override: Any) -> Any:
        return self._make(state["task"], {**state["kwargs"], **override})

    @staticmethod
    def _check_actor(actor: str) -> None:
        if actor not in ACTORS:
            msg = f"actor must be one of {ACTORS}, got {actor!r}"
            raise LabError(msg)

    @staticmethod
    def _actions(state: Mapping[str, Any]) -> jax.Array:
        return jnp.asarray(np.asarray(state["pulse"]["samples"], dtype=np.float64))

    # ------------------------------------------------------------------ read
    def status(self, since: int | None = None) -> dict[str, Any]:
        """The current experiment, the last runs and open hypotheses.

        With ``since`` (a revision you have seen) it also lists the events after it, so each actor
        sees what the other did.
        """
        state = self._read()
        env = self._env(state)
        spec = registry[state["task"]]
        model = env.model
        params = {
            name: {"value": float(v), "unit": model.parameter_specs()[name].unit}
            for name, v in model.parameter_values().items()
        }
        runs = sorted((self.path / "runs").glob("*.json"), key=lambda f: f.stat().st_mtime)
        recent = []
        for f in runs[-6:]:
            r = json.loads(f.read_text())
            recent.append(
                {
                    "id": r["id"],
                    "kind": r["kind"],
                    "label": r.get("label", ""),
                    "summary": r.get("summary", ""),
                }
            )
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "revision": state["revision"],
            "task": state["task"],
            "description": spec.description,
            "kwargs": state["kwargs"],
            "kwarg_help": spec.kwargs,
            "units": spec.units,
            "model_parameters": params,
            "control": {
                "horizon": int(env.horizon),
                "dt": float(env.dt),
                "action_bound": float(env.action_bound),
                "channels": int(env.action_dim),
            },
            "pulse": state["pulse"],
            "recent_runs": recent,
            "hypotheses": state["hypotheses"],
        }
        if since is not None:
            out["events_since"] = self.journal(since)
        return out

    # ------------------------------------------------------------------ edit
    def configure(
        self,
        actor: str,
        task: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
        *,
        replace: bool = False,
        why: str = "",
    ) -> dict[str, Any]:
        """Change the physical system: the task and/or its kwargs (merged unless ``replace``).

        The new system is built and checked before anything is stored. If the pulse no longer
        fits (other horizon or number of channels) it is replaced by the task reference pulse;
        if the bound shrank it is clipped. Both are reported.
        """
        self._check_actor(actor)
        kw_in = _jsonable_kwargs(kwargs or {})
        with self._locked() as st:
            new_task = task or st["task"]
            base = {} if (replace or new_task != st["task"]) else dict(st["kwargs"])
            new_kw = {**base, **kw_in}
            env = self._make(new_task, new_kw)
            notes = []
            p = np.asarray(st["pulse"]["samples"], dtype=np.float64)
            if p.shape != (env.horizon, env.action_dim):
                samples, source = self._reference_or_zero(new_task, env)
                st["pulse"] = {"samples": samples, "source": source}
                notes.append(f"pulse shape changed, pulse reset to {source}")
            elif np.max(np.abs(p), initial=0.0) > env.action_bound:
                st["pulse"]["samples"] = np.clip(p, -env.action_bound, env.action_bound).tolist()
                notes.append("pulse clipped to the new action bound")
            st["task"], st["kwargs"] = new_task, new_kw
            summary = f"{new_task} {new_kw}" + (f"; {'; '.join(notes)}" if notes else "")
            ev = self._event(
                st, actor, "configure", {"task": new_task, "kwargs": new_kw, "why": why}, summary
            )
        return {"revision": ev["revision"], "summary": summary}

    def set_pulse(
        self,
        actor: str,
        shape: str,
        *,
        samples: Sequence[Sequence[float]] | None = None,
        area: float = math.pi,
        sigma_fraction: float = 0.25,
        drag_beta: float = 0.0,
        channel: int = 0,
        factor: float = 1.0,
        why: str = "",
    ) -> dict[str, Any]:
        """Replace the pulse.

        Shapes: ``reference`` (the task's analytic pulse), ``zero``, ``gaussian`` (lifted Gaussian
        of the given ``area`` in rad on ``channel``, width ``sigma_fraction * T``, and with two
        channels a DRAG quadrature ``drag_beta * d/dt`` on the other channel), ``scale``
        (multiply the current pulse, one ``channel`` or all if ``channel = -1``), ``samples``
        (explicit array ``(horizon, channels)``). Values beyond the action bound are clipped and
        the count is reported.
        """
        self._check_actor(actor)
        if shape not in PULSE_SHAPES:
            msg = f"shape must be one of {PULSE_SHAPES}, got {shape!r}"
            raise LabError(msg)
        with self._locked() as st:
            env = self._env(st)
            h, c, b, dt = env.horizon, env.action_dim, float(env.action_bound), float(env.dt)
            cur = np.asarray(st["pulse"]["samples"], dtype=np.float64)
            if shape == "reference":
                p, _ = self._reference_or_zero(st["task"], env)
                p = np.asarray(p)
            elif shape == "zero":
                p = np.zeros((h, c))
            elif shape == "gaussian":
                if not (0 <= channel < c) or not (0 < sigma_fraction <= 1):
                    msg = f"need 0 <= channel < {c} and 0 < sigma_fraction <= 1"
                    raise LabError(msg)
                from qenvs.models.transmon import _gaussian_parts

                sigma = sigma_fraction * h * dt
                g, dg = (np.asarray(x) for x in _gaussian_parts(h, dt, sigma))
                amp = area / (g.sum() * dt)
                p = np.zeros((h, c))
                p[:, channel] = amp * g
                if c == 2 and drag_beta:
                    p[:, 1 - channel] = drag_beta * amp * dg
            elif shape == "scale":
                p = cur.copy()
                if channel == -1:
                    p *= factor
                elif 0 <= channel < c:
                    p[:, channel] *= factor
                else:
                    msg = f"channel must be -1 (all) or 0..{c - 1}"
                    raise LabError(msg)
            else:
                p = np.asarray(samples, dtype=np.float64)
                if p.shape != (h, c) or not np.all(np.isfinite(p)):
                    msg = f"samples must be finite with shape ({h}, {c}), got {p.shape}"
                    raise LabError(msg)
            clipped = int(np.sum(np.abs(p) > b))
            p = np.clip(p, -b, b)
            st["pulse"] = {"samples": p.tolist(), "source": f"{actor}:{shape}"}
            summary = f"pulse {shape}" + (
                f", {clipped} samples clipped to {b:g}" if clipped else ""
            )
            args = {
                "shape": shape,
                "area": area,
                "sigma_fraction": sigma_fraction,
                "drag_beta": drag_beta,
                "channel": channel,
                "factor": factor,
                "why": why,
            }
            if shape == "samples":
                args["samples"] = p.tolist()
            ev = self._event(st, actor, "set_pulse", args, summary)
        return {"revision": ev["revision"], "summary": summary, "clipped": clipped}

    def fork(self, actor: str, run_id: str, *, why: str = "") -> dict[str, Any]:
        """Restore the system and pulse of an earlier run (results stay in the history)."""
        self._check_actor(actor)
        rec = self.run_record(run_id)
        with self._locked() as st:
            self._make(rec["task"], rec["kwargs"])
            st["task"], st["kwargs"], st["pulse"] = rec["task"], rec["kwargs"], rec["pulse"]
            ev = self._event(
                st,
                actor,
                "fork",
                {"run": run_id, "why": why},
                f"restored system and pulse of {run_id}",
                run=run_id,
            )
        return {"revision": ev["revision"], "summary": f"restored {run_id}"}

    def note(self, actor: str, text: str) -> dict[str, Any]:
        """A free-text note in the journal (a question, an idea, an objection)."""
        self._check_actor(actor)
        with self._locked() as st:
            ev = self._event(st, actor, "note", {"text": str(text)}, str(text)[:200])
        return {"revision": ev["revision"]}

    # ------------------------------------------------------------------ compute
    def run(self, actor: str, *, label: str = "", why: str = "") -> dict[str, Any]:
        """Simulate the current pulse: final diagnostics, their trajectory and a solver check."""
        self._check_actor(actor)
        with self._locked() as st:
            env = self._env(st)
            a = self._actions(st)
            traj = _trajectory(env, a)
            final = {k: v[-1] for k, v in traj.items() if k != "t"}
            other = _final_info(env.__class__(**{**_fields(env), "method": _second_method(env)}), a)
            diff = abs(other["fidelity"] - final["fidelity"])
            check = {
                "solver_agreement": diff,
                "tolerance": _solver_tolerance(),
                "passed": bool(diff <= _solver_tolerance()),
                "methods": [type(env.method).__name__, type(_second_method(env)).__name__],
                "x64": _x64(),
            }
            summary = ", ".join(
                f"{k} {v:.6g}" for k, v in final.items() if k in ("fidelity", "leakage")
            )
            run_id = self._new_run(
                st,
                "r",
                {
                    "kind": "run",
                    "actor": actor,
                    "label": label,
                    "final": final,
                    "trajectory": traj,
                    "check": check,
                    "summary": summary,
                },
            )
            self._event(st, actor, "run", {"label": label, "why": why}, summary, run=run_id)
        return {"run": run_id, "final": final, "check": check}

    def sweep(
        self,
        actor: str,
        parameter: str,
        values: Sequence[float],
        *,
        label: str = "",
        why: str = "",
    ) -> dict[str, Any]:
        """Final diagnostics of the current pulse while one quantity takes several values.

        ``parameter`` is a numeric task kwarg (for example ``anharmonicity_ghz``, ``detuning_ghz``,
        ``levels``, ``t1_us``) or ``amplitude_scale`` (the whole pulse multiplied, a calibration
        error). At most ``SWEEP_MAX`` values; ``horizon`` cannot be swept.
        """
        self._check_actor(actor)
        vals = [float(v) for v in values]
        if not 1 <= len(vals) <= SWEEP_MAX or not all(math.isfinite(v) for v in vals):
            msg = f"values must be 1 to {SWEEP_MAX} finite numbers"
            raise LabError(msg)
        if parameter in STRUCTURAL_KWARGS:
            msg = f"{parameter!r} changes the pulse shape and cannot be swept"
            raise LabError(msg)
        with self._locked() as st:
            a = self._actions(st)
            rows = []
            for v in vals:
                if parameter == "amplitude_scale":
                    env, act = self._env(st), a * v
                else:
                    val: Any = int(v) if parameter == "levels" else v
                    env, act = self._env(st, **{parameter: val}), a
                rows.append(_final_info(env, jnp.clip(act, -env.action_bound, env.action_bound)))
            metrics = {k: [r[k] for r in rows] for k in rows[0]}
            best = int(np.argmax(metrics["fidelity"]))
            summary = (
                f"{parameter} over {len(vals)} values: fidelity {min(metrics['fidelity']):.4g}"
                f" to {max(metrics['fidelity']):.4g}, best at {vals[best]:g}"
            )
            run_id = self._new_run(
                st,
                "s",
                {
                    "kind": "sweep",
                    "actor": actor,
                    "label": label,
                    "parameter": parameter,
                    "values": vals,
                    "metrics": metrics,
                    "summary": summary,
                },
            )
            self._event(
                st,
                actor,
                "sweep",
                {"parameter": parameter, "values": vals, "label": label, "why": why},
                summary,
                run=run_id,
            )
        return {"run": run_id, "parameter": parameter, "values": vals, "metrics": metrics}

    def optimize(
        self,
        actor: str,
        *,
        steps: int = 200,
        learning_rate: float | None = None,
        robust: Mapping[str, Sequence[float]] | None = None,
        label: str = "",
        why: str = "",
    ) -> dict[str, Any]:
        """Gradient ascent (GRAPE with Adam) on the final fidelity, starting from the current pulse.

        ``robust`` maps one numeric task kwarg (or ``amplitude_scale``) to values; the objective is
        then the mean fidelity over them. The optimised pulse becomes the current pulse; the
        history and the start and end fidelities are stored in the run.
        """
        self._check_actor(actor)
        steps = int(steps)
        if not 1 <= steps <= OPTIMIZE_MAX_STEPS:
            msg = f"steps must be 1 to {OPTIMIZE_MAX_STEPS}"
            raise LabError(msg)
        robust = dict(robust or {})
        if len(robust) > 1:
            msg = "robust takes one parameter (with up to 9 values)"
            raise LabError(msg)
        with self._locked() as st:
            env = self._env(st)
            b = float(env.action_bound)
            members: list[tuple[Any, float]] = [(env, 1.0)]
            if robust:
                ((name, vals),) = robust.items()
                vals = [float(v) for v in vals]
                if not 1 <= len(vals) <= 9 or name in STRUCTURAL_KWARGS:
                    msg = "robust values: 1 to 9 numbers, and not horizon"
                    raise LabError(msg)
                if name == "amplitude_scale":
                    members = [(env, v) for v in vals]
                else:
                    members = [(self._env(st, **{name: v}), 1.0) for v in vals]

            def loss(x: jax.Array) -> jax.Array:
                return sum(_objective(e, jnp.clip(x * s, -b, b)) for e, s in members) / len(members)

            vg = jax.jit(jax.value_and_grad(loss))
            x = self._actions(st)
            opt = _Adam(learning_rate or 0.02 * b)
            start, _ = vg(x)
            history, best, best_x = [], float(start), x
            for k in range(steps):
                f, g = vg(x)
                if float(f) > best:
                    best, best_x = float(f), x
                if k % max(1, steps // 50) == 0:
                    history.append([k, float(f)])
                x = jnp.clip(opt.step(x, g), -b, b)
            f_end = float(vg(x)[0])
            if f_end > best:
                best, best_x = f_end, x
            history.append([steps, f_end])
            st["pulse"] = {"samples": _floats(best_x), "source": f"{actor}:optimize"}
            summary = f"objective {float(start):.6g} -> {best:.6g} in {steps} steps" + (
                f", robust over {next(iter(robust))}" if robust else ""
            )
            run_id = self._new_run(
                st,
                "o",
                {
                    "kind": "optimize",
                    "actor": actor,
                    "label": label,
                    "steps": steps,
                    "robust": robust,
                    "start": float(start),
                    "best": best,
                    "history": history,
                    "summary": summary,
                },
            )
            self._event(
                st,
                actor,
                "optimize",
                {"steps": steps, "robust": robust, "label": label, "why": why},
                summary,
                run=run_id,
            )
        return {"run": run_id, "start": float(start), "best": best, "summary": summary}

    def sensitivity(self, actor: str, *, label: str = "", why: str = "") -> dict[str, Any]:
        """Exact derivatives of the final fidelity (automatic differentiation).

        With respect to every pulse sample (where the pulse matters) and every declared model
        parameter (which miscalibration hurts most), in the units of ``status``.
        """
        self._check_actor(actor)
        with self._locked() as st:
            env = self._env(st)
            a = self._actions(st)
            pulse_grad = jax.grad(lambda x: _objective(env, x))(a)
            names = list(env.model.parameter_values())
            values = {n: jnp.asarray(float(v)) for n, v in env.model.parameter_values().items()}

            def f_params(vals: dict[str, jax.Array]) -> jax.Array:
                e = env.__class__(**{**_fields(env), "model": env.model.with_parameters(**vals)})
                return _objective(e, a)

            pg = jax.grad(f_params)(values) if names else {}
            params = {n: float(pg[n]) for n in names}
            summary = "dF/d" + ", dF/d".join(f"{n} {v:.3g}" for n, v in params.items())
            run_id = self._new_run(
                st,
                "d",
                {
                    "kind": "sensitivity",
                    "actor": actor,
                    "label": label,
                    "pulse_gradient": _floats(pulse_grad),
                    "parameter_gradient": params,
                    "summary": summary,
                },
            )
            self._event(st, actor, "sensitivity", {"label": label, "why": why}, summary, run=run_id)
        return {
            "run": run_id,
            "parameter_gradient": params,
            "pulse_gradient_norm_per_channel": _floats(jnp.linalg.norm(pulse_grad, axis=0)),
        }

    # ------------------------------------------------------------------ hypotheses
    def hypothesize(
        self,
        actor: str,
        statement: str,
        *,
        metric: str,
        relation: str | None = None,
        value: float | None = None,
        baseline_run: str | None = None,
        trend: str | None = None,
    ) -> dict[str, Any]:
        """Record a hypothesis with a prediction that :meth:`test` can decide from a run.

        Forms: ``metric relation value`` (for example leakage < 1e-4), ``metric relation`` the
        same metric of ``baseline_run`` (better or worse than an earlier run), or for a sweep
        ``trend`` increasing or decreasing over the swept values.
        """
        self._check_actor(actor)
        if trend is not None:
            if trend not in TRENDS:
                msg = f"trend must be one of {TRENDS}"
                raise LabError(msg)
            prediction: dict[str, Any] = {"metric": metric, "trend": trend}
        else:
            if relation not in RELATIONS:
                msg = f"relation must be one of {RELATIONS} (or give trend for a sweep)"
                raise LabError(msg)
            if (value is None) == (baseline_run is None):
                msg = "give exactly one of value or baseline_run"
                raise LabError(msg)
            if baseline_run is not None:
                self._metric_of(self.run_record(baseline_run), metric)
            prediction = {
                "metric": metric,
                "relation": relation,
                "value": value,
                "baseline_run": baseline_run,
            }
        with self._locked() as st:
            hid = f"h{len(st['hypotheses']) + 1}"
            st["hypotheses"].append(
                {
                    "id": hid,
                    "by": actor,
                    "statement": str(statement),
                    "prediction": prediction,
                    "status": "open",
                    "tests": [],
                    "disputes": [],
                }
            )
            ev = self._event(
                st,
                actor,
                "hypothesize",
                {"id": hid, "statement": statement, "prediction": prediction},
                f"{hid}: {statement}"[:200],
            )
        return {"id": hid, "revision": ev["revision"]}

    @staticmethod
    def _metric_of(rec: Mapping[str, Any], metric: str) -> float:
        if rec["kind"] != "run":
            msg = f"run {rec['id']} is a {rec['kind']}; a value prediction needs a run"
            raise LabError(msg)
        if metric not in rec["final"]:
            msg = f"metric {metric!r} not in run {rec['id']}; available: {sorted(rec['final'])}"
            raise LabError(msg)
        return float(rec["final"][metric])

    def test(self, actor: str, hypothesis: str, run_id: str) -> dict[str, Any]:
        """Decide a hypothesis on a stored run. The verdict and the numbers go into the record."""
        self._check_actor(actor)
        rec = self.run_record(run_id)
        with self._locked() as st:
            h = next((x for x in st["hypotheses"] if x["id"] == hypothesis), None)
            if h is None:
                msg = f"no hypothesis {hypothesis!r}"
                raise LabError(msg)
            pr = h["prediction"]
            if "trend" in pr:
                if rec["kind"] != "sweep" or pr["metric"] not in rec["metrics"]:
                    msg = f"a trend prediction needs a sweep run with metric {pr['metric']!r}"
                    raise LabError(msg)
                ys = np.asarray(rec["metrics"][pr["metric"]])
                order = np.argsort(rec["values"])
                d = np.diff(ys[order])
                ok = bool(np.all(d >= 0) if pr["trend"] == "increasing" else np.all(d <= 0))
                detail = (
                    f"{pr['metric']} over {rec['parameter']}, predicted {pr['trend']}: "
                    f"{[round(float(y), 6) for y in ys[order]]}"
                )
            else:
                x = self._metric_of(rec, pr["metric"])
                ref = (
                    pr["value"]
                    if pr["value"] is not None
                    else self._metric_of(self.run_record(pr["baseline_run"]), pr["metric"])
                )
                ok = bool(
                    {"<": x < ref, "<=": x <= ref, ">": x > ref, ">=": x >= ref}[pr["relation"]]
                )
                detail = f"{pr['metric']} = {x:.6g}, predicted {pr['relation']} {ref:.6g}"
            verdict = "supported" if ok else "refuted"
            h["status"] = verdict
            h["tests"].append({"run": run_id, "verdict": verdict, "detail": detail, "by": actor})
            ev = self._event(
                st,
                actor,
                "test",
                {"id": hypothesis, "run": run_id},
                f"{hypothesis} {verdict} by {run_id}: {detail}",
                run=run_id,
            )
        return {"id": hypothesis, "verdict": verdict, "detail": detail, "revision": ev["revision"]}

    def dispute(self, actor: str, hypothesis: str, reason: str) -> dict[str, Any]:
        """Object to a hypothesis or its verdict; it stays disputed until the next test."""
        self._check_actor(actor)
        with self._locked() as st:
            h = next((x for x in st["hypotheses"] if x["id"] == hypothesis), None)
            if h is None:
                msg = f"no hypothesis {hypothesis!r}"
                raise LabError(msg)
            h["status"] = "disputed"
            h["disputes"].append({"by": actor, "reason": str(reason)})
            ev = self._event(
                st,
                actor,
                "dispute",
                {"id": hypothesis, "reason": reason},
                f"{hypothesis} disputed: {reason}"[:200],
            )
        return {"id": hypothesis, "revision": ev["revision"]}


def _fields(env: Any) -> dict[str, Any]:
    """Constructor fields of a functional environment (to rebuild it with one field changed)."""
    import dataclasses

    return {f.name: getattr(env, f.name) for f in dataclasses.fields(env) if f.init}


__all__ = ["ACTORS", "DEFAULT_TASK", "GateControl", "Lab", "LabError"]
