"""Measure the errors behind ``qenvs.verify.TOLERANCES`` and check them on held-out pulses.

The tolerances of ``solver``, ``grid`` and ``recorded_value`` (other precision) are ten times
the largest error measured on the calibration pulses, rounded up to 1, 2 or 5 times a power of
ten, at least 1e-10 (float64) or 1e-5 (float32). The held-out pulses are not used for the
tolerances; on them the script counts checks that fail (false failures).

    # once with x64 (default) and once without, then combine
    python scripts/verify_tolerances.py measure calibration cal64.jsonl
    JAX_ENABLE_X64=0 python scripts/verify_tolerances.py measure calibration cal32.jsonl
    python scripts/verify_tolerances.py table cal64.jsonl cal32.jsonl
    python scripts/verify_tolerances.py measure holdout hold64.jsonl
    python scripts/verify_tolerances.py falsefail hold64.jsonl

The checks of the second stage (``quantum_channel``, with its own tolerance measured on the
calibration pulses, ``independent_model``, which uses the ``solver`` tolerance, and
``truncation``, a physical verdict against the accuracy limit) are measured on the tasks they
apply to with ``measure2``; ``falsefail2`` counts numerical
failures and the pulses whose float32 ``truncation`` verdict differs from float64::

    python scripts/verify_tolerances.py measure2 calibration ch64.jsonl quantum_channel
    JAX_ENABLE_X64=0 python scripts/verify_tolerances.py measure2 calibration ch32.jsonl \
        quantum_channel
    python scripts/verify_tolerances.py table ch64.jsonl ch32.jsonl
    python scripts/verify_tolerances.py measure2 holdout s2hold64.jsonl
    JAX_ENABLE_X64=0 python scripts/verify_tolerances.py measure2 holdout s2hold32.jsonl
    python scripts/verify_tolerances.py falsefail2 s2hold32.jsonl s2hold64.jsonl

Every registered task runs at its default kwargs and with the dissipation below switched on.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", os.environ.get("JAX_ENABLE_X64", "1") != "0")

import numpy as np  # noqa: E402

import qenvs  # noqa: E402
from qenvs.pulses import Pulse  # noqa: E402
from qenvs.registry import registry  # noqa: E402
from qenvs.verify import PAGES, verify_pulse  # noqa: E402

STAGE2 = ["truncation", "quantum_channel", "independent_model"]

OPEN_KWARGS = {
    "qubit/StateTransfer-v0": {"gamma1": 0.1, "gamma_phi": 0.05},
    "battery/TwoLevel-v0": {"gamma1": 0.1, "gamma_phi": 0.05},
    "qubit/LandauZener-v0": {"gamma_phi": 0.05},
    "transfer/LambdaSTIRAP-v0": {"gamma": 0.05},
    "transmon/XGate-v0": {"t1_us": 50.0, "t2_us": 40.0},
    "transmon/SXGate-v0": {"t1_us": 50.0, "t2_us": 40.0},
    "transmon/CRGate-v0": {"t1_c_us": 50.0, "t1_t_us": 50.0},
    "battery/Dicke-v0": {"kappa": 0.1},
}
FLOOR = {"float64": 1e-10, "float32": 1e-5}


def pulses(which: str, env, spec) -> dict[str, tuple[np.ndarray, dict]]:
    """The pulse set ``which`` for ``env``.

    Calibration: the reference pulse (0.3 of the bound without one), three random pulses (and
    one of them padded, added by ``measure``), zero, the full bound, bang-bang (sign switch
    every sample), a one-sample spike and asymmetric channels. Held out, a different set of
    the same kinds: two more random pulses, a random pulse twice as long, half the bound,
    bang-bang switching every three samples, two opposite spikes and a sine.
    """
    b, n, shape = float(env.action_bound), env.horizon, (env.horizon, env.action_dim)
    rng = np.random.default_rng
    k = np.arange(n)[:, None]
    if which == "calibration":
        ref = np.asarray(spec.reference(env)) if spec.reference else np.full(shape, 0.3 * b)
        spike = np.zeros(shape)
        spike[n // 2] = b
        asym = rng(13).uniform(-b, b, shape)
        asym[:, 1:] = 0.3 * b
        out = {"ref": (np.clip(ref, -b, b), {})}
        out |= {f"rand{s}": (rng(s).uniform(-b, b, shape), {}) for s in range(3)}
        return out | {
            "zero": (np.zeros(shape), {}),
            "full": (np.full(shape, b), {}),
            "bangbang": (b * np.broadcast_to(np.where(k % 2 == 0, 1.0, -1.0), shape), {}),
            "spike": (spike, {}),
            "asymmetric": (asym, {}),
        }
    spikes = np.zeros(shape)
    spikes[n // 4], spikes[(3 * n) // 4] = b, -b
    return {
        "rand10": (rng(10).uniform(-b, b, shape), {}),
        "rand11": (rng(11).uniform(-b, b, shape), {}),
        "long": (rng(12).uniform(-b, b, (2 * n, env.action_dim)), {"horizon": 2}),
        "half": (np.full(shape, 0.5 * b), {}),
        "bangbang3": (b * np.broadcast_to(np.where(k // 3 % 2 == 0, 1.0, -1.0), shape), {}),
        "spikes": (spikes, {}),
        "sine": (b * np.broadcast_to(np.sin(2 * np.pi * 3 * k / n), shape), {}),
    }


def measure(which: str, path: str, stage: str = "1", only: str | None = None) -> None:
    """Write one JSON line per task configuration and pulse: solver and grid results.

    With ``stage="2"``: the checks of the second stage, on the tasks with a page; ``only`` is a
    comma-separated subset of them.
    """
    prec = "float64" if jax.config.jax_enable_x64 else "float32"
    checks = ["solver", "grid"] if stage == "1" else (only.split(",") if only else STAGE2)
    with Path(path).open("w") as f:
        for tid, spec in sorted(registry.items()):
            if stage == "2" and tid not in PAGES:
                continue
            for kw in ({}, OPEN_KWARGS.get(tid)):
                if kw is None:
                    continue
                env = qenvs.make(tid, **kw)
                if not env.pulse_controls:
                    continue
                key = type(env.model).__name__ + (":open" if env.model.is_open else "")
                for label, (a, extra) in pulses(which, env, spec).items():
                    kwargs = dict(kw)
                    if "horizon" in extra:
                        kwargs["horizon"] = extra["horizon"] * env.horizon
                    p = Pulse.from_actions(a, env.dt, task_id=tid, task_kwargs=kwargs)
                    variants = [(label, p)]
                    if which == "calibration" and label == "rand0":
                        variants.append(("rand0_padded", p.pad(n_samples=int(1.5 * len(a)))))
                    for lab, q in variants:
                        # calibration measures with no accuracy limit; held out judges as shipped
                        limit = {"accuracy_limit": 1.0} if which == "calibration" else {}
                        rep = verify_pulse(q, checks=checks, **limit)
                        row = {"prec": prec, "task": tid, "key": key, "pulse": lab}
                        for c in rep.checks:
                            row[c.name] = [c.status, c.error, c.tolerance]
                        if stage == "1":
                            row["objective"] = rep.check("grid").details.get("objective")
                        f.write(json.dumps(row) + "\n")
                        f.flush()


def round_up(v: float, floor: float) -> float:
    """Ten times ``v``, at least ``floor``, rounded up to 1, 2 or 5 times a power of ten."""
    v = max(10 * v, floor)
    e = math.floor(math.log10(v))
    return next(s * 10**e for s in (1, 2, 5, 10) if v / 10**e <= s * (1 + 1e-9))


def _rows(*paths: str) -> list[dict]:
    return [json.loads(line) for p in paths for line in Path(p).read_text().splitlines()]


def table(path64: str, path32: str) -> None:
    """Print the measured maxima and the tolerances they give."""
    rows = _rows(path64, path32)
    worst: dict[tuple[str, str, str], float] = {}
    objective: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in rows:
        for check in ("solver", "grid", "quantum_channel"):
            err = r.get(check, [None, None])[1]
            if err is not None:
                k = (r["prec"], r["key"], check)
                worst[k] = max(worst.get(k, 0.0), err)
        if r.get("objective") is not None:
            objective.setdefault((r["task"], r["key"], r["pulse"]), {})[r["prec"]] = r["objective"]
    cross: dict[str, float] = {}
    for (_, key, _), v in objective.items():
        if len(v) == 2:
            cross[key] = max(cross.get(key, 0.0), abs(v["float64"] - v["float32"]))
    for (prec, key, check), v in sorted(worst.items()):
        print(f"{prec} {key:24s} {check:7s} measured {v:.1e} -> {round_up(v, FLOOR[prec]):.0e}")
    for key, v in sorted(cross.items()):
        print(f"cross   {key:24s} measured {v:.1e} -> {round_up(v, FLOOR['float32']):.0e}")


def falsefail(path: str) -> None:
    """Count the held-out pulses on which solver or grid fails."""
    rows = _rows(path)
    fails = [r for r in rows if "fail" in (r["solver"][0], r["grid"][0])]
    ratio = max(
        r[c][1] / r[c][2]
        for r in rows
        for c in ("solver", "grid")
        if r[c][2] and r[c][1] is not None
    )
    print(
        f"{len(rows)} pulses, {len(fails)} with a false failure, "
        f"largest error / tolerance {ratio:.3g}"
    )
    for r in fails:
        print(" ", r)


def measure2(which: str, path: str, only: str | None = None) -> None:
    """``measure`` for the checks of the second stage."""
    measure(which, path, stage="2", only=only)


def falsefail2(path: str, path64: str | None = None) -> None:
    """Numerical failures of the second stage, and float32 truncation verdicts unlike float64."""
    rows = _rows(path)
    numeric = ("quantum_channel", "independent_model")
    fails = [r for r in rows if any(r.get(c, ["n/a"])[0] == "fail" for c in numeric)]
    ratios = [
        r[c][1] / r[c][2]
        for r in rows
        for c in numeric
        if c in r and r[c][2] and r[c][1] is not None and r[c][0] in ("pass", "fail")
    ]
    print(
        f"{len(rows)} pulses, {len(fails)} with a numerical failure, largest error / "
        f"tolerance {max(ratios, default=0.0):.3g}"
    )
    for r in fails:
        print(" ", r)
    trunc = [r for r in rows if r.get("truncation", ["n/a"])[0] != "n/a"]
    verdicts: dict[str, int] = {}
    for r in trunc:
        verdicts[r["truncation"][0]] = verdicts.get(r["truncation"][0], 0) + 1
    print(f"truncation verdicts: {verdicts}")
    if path64 is not None:
        ref = {(r["task"], r["key"], r["pulse"]): r for r in _rows(path64)}
        differ = [
            r
            for r in trunc
            if r["truncation"][0] != ref[(r["task"], r["key"], r["pulse"])]["truncation"][0]
        ]
        print(f"{len(differ)} truncation verdicts differ from float64")
        for r in differ:
            print(" ", r["task"], r["key"], r["pulse"], r["truncation"])


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {
        "measure": measure,
        "measure2": measure2,
        "table": table,
        "falsefail": falsefail,
        "falsefail2": falsefail2,
    }[cmd](*args)
