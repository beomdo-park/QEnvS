"""Converter resolution on the Landau-Zener task: rounded and searched infidelities.

Reproduces the exploratory table in ``docs/design/finite-resolution-control.md``. Default task
(closed system, ``B = 5``, ``T = 5``, 25 steps). "rounded" is the best of three continuous optima
(L-BFGS-B from seeded random starts) after rounding to the converter levels; "searched" is a
coordinate search over the levels, started from the rounded optima and five seeded random level
sequences, an upper bound on the discrete optimum. All evaluations go through
``FiniteResolution(task, bits).rollout``.

Run with ``JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python examples/finite_resolution_landau_zener.py``.
The numbers are exploratory: they depend on the starts and support no threshold or scaling claim.
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import qenvs
from qenvs.wrappers import FiniteResolution, quantize


def infidelity(env):
    """``1 - F`` of the final state as a jitted function of the actions ``(horizon,)``."""

    def f(x):
        state, _ = env.rollout(x[:, None])
        return 1.0 - env.info(state)["fidelity"]

    return jax.jit(f)


def continuous_optima(task, starts, seed):
    """L-BFGS-B optima of the unquantised task from ``starts`` seeded random sequences."""
    bound, n = task.action_bound, task.horizon
    f = infidelity(task)
    value_and_grad = jax.jit(jax.value_and_grad(f))
    rng = np.random.default_rng(seed)
    optima = []
    for _ in range(starts):
        res = minimize(
            lambda x: tuple(np.asarray(v, dtype=float) for v in value_and_grad(jnp.asarray(x))),
            rng.uniform(-bound, bound, n),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-bound, bound)] * n,
            options={"maxiter": 2000, "ftol": 1e-16, "gtol": 1e-13},
        )
        optima.append(res.x)
    return [float(f(jnp.asarray(x))) for x in optima], optima


def levels(bits, bound):
    """The converter levels, read off :func:`quantize` on a fine grid."""
    grid = jnp.linspace(-bound, bound, 2**18 + 1)
    return np.unique(np.asarray(quantize(grid, bits, bound)))


def coordinate_search(f_batch, x, grid, rng, sweeps):
    """Greedy one-sample-at-a-time search over ``grid`` until a sweep changes nothing."""
    x = np.array(x)
    best = float(f_batch(x[None])[0])
    for _ in range(sweeps):
        improved = False
        for i in rng.permutation(x.size):
            candidates = np.tile(x, (grid.size, 1))
            candidates[:, i] = grid
            values = np.asarray(f_batch(jnp.asarray(candidates)))
            j = int(values.argmin())
            if values[j] < best - 1e-18:
                best, x, improved = float(values[j]), candidates[j], True
        if not improved:
            break
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 8])
    parser.add_argument("--search-bits", type=int, nargs="*", default=[2, 3, 4])
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--random-searches", type=int, default=5)
    parser.add_argument("--sweeps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    task = qenvs.make("qubit/LandauZener-v0")
    bound = task.action_bound
    cont, optima = continuous_optima(task, args.starts, args.seed)
    rows = []
    for bits in args.bits:
        env = FiniteResolution(task, bits)
        f = infidelity(env)
        rounded = [float(f(jnp.asarray(x))) for x in optima]
        row = {"bits": bits, "rounded": min(rounded), "rounded_each": rounded, "searched": None}
        if bits in args.search_bits:
            grid = levels(bits, bound)
            rng = np.random.default_rng(args.seed + 1000 + bits)
            f_batch = jax.jit(jax.vmap(f))
            q = [np.asarray(quantize(jnp.asarray(x), bits, bound)) for x in optima]
            q += [rng.choice(grid, task.horizon) for _ in range(args.random_searches)]
            row["searched"] = min(coordinate_search(f_batch, x, grid, rng, args.sweeps) for x in q)
        rows.append(row)

    result = {
        "task": "qubit/LandauZener-v0",
        "horizon": task.horizon,
        "dt": float(task.dt),
        "bound": float(bound),
        "x64": bool(jax.config.jax_enable_x64),
        "seed": args.seed,
        "continuous": cont,
        "rows": rows,
    }
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"continuous optima 1 - F: {', '.join(f'{c:.1e}' for c in cont)}")
    print("| bits | rounded | searched |")
    print("|---|---|---|")
    for r in rows:
        searched = "not run" if r["searched"] is None else f"{r['searched']:.1e}"
        print(f"| {r['bits']} | {r['rounded']:.1e} | {searched} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
