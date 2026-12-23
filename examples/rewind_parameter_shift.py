"""Learn the unitary-rewind task from pass or fail bits only (parameter-shift rule).

The learner keeps one 8 x 8 unitary per step. In every episode it turns one randomly chosen step
by +90 or -90 degrees about one randomly chosen Pauli axis. The difference of the mean rewards of
both signs is the exact derivative of the score along that axis. The learner then multiplies small
rotations onto its unitaries, so the 63 angles of an update always start at zero. There all 63
directions act with equal strength; at large random angles many of them have almost no effect.

The learner sees rewards only. ``evaluate_unitaries`` is called for the printed curve and has no
influence on learning.

Run with ``JAX_PLATFORMS=cpu python examples/rewind_parameter_shift.py --seeds 0 1 2 3`` (about one
minute per seed on one CPU core).
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp

import qenvs
from qenvs.certificates import REWIND_NO_JOINT_BOUND
from qenvs.envs.rewind import controller_unitary


def train(env, seed, episodes=4_000_000, batch=4096, lr=0.04, evaluations=20):
    """Exact scores at ``evaluations`` equally spaced times and the final unitaries."""
    steps, axes = env.horizon, env.action_dim
    size = steps * axes
    quarter = jnp.pi / 2 * jnp.eye(axes)
    turns = jnp.stack([jax.vmap(controller_unitary)(s * quarter) for s in (1.0, -1.0)])
    chunk = max(1, episodes // batch // evaluations)
    updates = chunk * evaluations

    def episode(key, ws, k, minus):
        t, axis = k // axes, k % axes
        shifted = ws.at[t].set(turns[minus, axis] @ ws[t])
        return env.rollout_unitaries(shifted, key)[1].sum()

    def update(carry, key):
        ws, mean, square, baseline, i = carry
        k_axis, k_sign, k_episode = jax.random.split(key, 3)
        k = jax.random.randint(k_axis, (batch,), 0, size)
        minus = jax.random.randint(k_sign, (batch,), 0, 2)
        keys = jax.random.split(k_episode, batch)
        rewards = jax.vmap(episode, (0, None, 0, 0))(keys, ws, k, minus)
        # derivative = (E[reward | +] - E[reward | -]) / 2; the baseline only lowers the noise
        signed = (rewards - baseline) * (1 - 2 * minus)
        grad = (jnp.zeros(size).at[k].add(signed) * size / batch).reshape(steps, axes)
        mean = 0.9 * mean + 0.1 * grad
        square = 0.999 * square + 0.001 * jnp.mean(grad**2, 1, keepdims=True)
        rate = lr * (1 + jnp.cos(jnp.pi * i / updates)) / 2
        scale = jnp.sqrt(square / (1 - 0.999 ** (i + 1))) + 1e-6
        angles = rate * mean / (1 - 0.9 ** (i + 1)) / scale
        ws = jax.vmap(controller_unitary)(angles) @ ws
        ws = 1.5 * ws - 0.5 * ws @ ws.conj().swapaxes(1, 2) @ ws  # remove rounding drift
        return (ws, mean, square, 0.95 * baseline + 0.05 * rewards.mean(), i + 1), None

    key_start, key_train = jax.random.split(jax.random.PRNGKey(seed))
    re, im = jax.random.normal(key_start, (2, steps, 8, 8))
    ws = jnp.linalg.qr(re + 1j * im)[0]
    carry = (ws, jnp.zeros((steps, axes)), jnp.zeros((steps, 1)), jnp.asarray(0.25), 0)
    run = jax.jit(lambda c, ks: jax.lax.scan(update, c, ks)[0])
    scores = []
    for ks in jax.random.split(key_train, updates).reshape(evaluations, chunk, -1):
        carry = run(carry, ks)
        scores.append(float(env.evaluate_unitaries(carry[0])))
    return scores, carry[0]


def main(argv=None):
    """Train every seed and print one JSON line each."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes", type=int, default=4_000_000)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=0.04)
    args = parser.parse_args(argv)
    env = qenvs.make("rewind/Practice-v0")
    out = []
    for seed in args.seeds:
        scores, _ = train(env, seed, args.episodes, args.batch, args.lr)
        used = args.episodes // args.batch // len(scores) * args.batch  # episodes per score
        above = [i for i, s in enumerate(scores) if s > REWIND_NO_JOINT_BOUND]
        out.append(
            {
                "seed": seed,
                "episodes": used * len(scores),
                "score": round(scores[-1], 4),
                "episodes_to_line": used * (above[0] + 1) if above else None,
                "curve": [round(s, 3) for s in scores],
            }
        )
        print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    main()
