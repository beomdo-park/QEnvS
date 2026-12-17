"""Finite-resolution control: quantize levels, gradients and nesting with ControlErrors.

Gates of docs/design/finite-resolution-control.md.
"""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qenvs
from qenvs.distributions import Normal
from qenvs.wrappers import ControlErrors, FiniteResolution, quantize
from qenvs.wrappers.control import apply_control_errors

BITS = range(2, 17)
DTYPES = (np.float32, np.float64)
RNG = np.random.default_rng(20261215)
BOUNDS = [0.1, 1.0, 2.0, 0.314, 3.3, 7.0 / 3.0, *RNG.uniform(0.05, 20.0, size=12)]


def x32():
    """Context with jax x64 off (conftest turns it on)."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(False)
    from jax.experimental import disable_x64

    return disable_x64()


def ulp(x, dtype):
    return np.spacing(np.abs(np.asarray(x, dtype)))


def task(**kw):
    return qenvs.make("qubit/StateTransfer-v0", horizon=6, dt=0.5, **kw)


def scalar(v, *, bits, bound, dtype):
    return np.asarray(quantize(jnp.asarray(np.asarray([v], dtype)), bits, bound))[0]


def probes(bound, n, dtype, rng):
    """Random actions inside and outside the bound, plus the awkward points."""
    a = rng.uniform(-1.5 * bound, 1.5 * bound, size=n)
    return np.concatenate([a, [0.0, -0.0, bound, -bound, 2 * bound, -3 * bound]]).astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bits", BITS)
class TestLevels:
    def run(self, bits, dtype):
        rng = np.random.default_rng(bits)
        for bound in BOUNDS:
            a = probes(bound, 200, dtype, rng)
            q = np.asarray(quantize(jnp.asarray(a), bits, bound))
            assert q.dtype == dtype
            yield bound, a, q

    def test_error_at_most_half_step_plus_4_ulp(self, bits, dtype):
        n = 2 ** (bits - 1) - 1
        for bound, a, q in self.run(bits, dtype):
            c = np.clip(a.astype(np.float64), -bound, bound)
            err = np.abs(q.astype(np.float64) - c)
            tol = bound / n / 2 + 4 * ulp(bound, dtype)
            assert np.all(err <= tol), (bound, err.max(), tol)
            assert np.all(np.abs(q) <= dtype(bound))

    def test_zero_and_bounds_exact_and_odd(self, bits, dtype):
        for bound, a, q in self.run(bits, dtype):
            b = dtype(bound)
            f = functools.partial(scalar, bits=bits, bound=bound, dtype=dtype)
            assert f(0.0) == 0.0
            assert f(bound) == b
            assert f(-bound) == -b
            assert f(5 * bound) == b
            assert f(-5 * bound) == -b
            qn = np.asarray(quantize(jnp.asarray(-a), bits, bound))
            assert np.array_equal(qn, -q)

    def test_idempotent(self, bits, dtype):
        for bound, _a, q in self.run(bits, dtype):
            q2 = np.asarray(quantize(jnp.asarray(q), bits, bound))
            assert np.array_equal(q2, q), bound

    def test_number_of_levels(self, bits, dtype):
        bound = 1.7
        grid = jnp.asarray(np.linspace(-bound, bound, 4001), dtype)
        levels = np.unique(np.asarray(quantize(grid, bits, bound)))
        if bits <= 11:
            assert len(levels) == 2 ** (bits - 1) * 2 - 1


def test_two_bits_is_bang_off_bang():
    a = jnp.asarray([-2.0, -0.6, -0.4, 0.0, 0.4, 0.6, 2.0])
    assert np.array_equal(np.asarray(quantize(a, 2, 1.0)), [-1, -1, 0, 0, 0, 1, 1])


class TestGradient:
    def test_forward_identical_for_both_modes(self):
        a = jnp.linspace(-3.0, 3.0, 101)
        for bits in (2, 3, 8):
            assert np.array_equal(
                np.asarray(quantize(a, bits, 1.5, gradient="straight_through")),
                np.asarray(quantize(a, bits, 1.5, gradient="zero")),
            )

    def test_straight_through_derivative(self):
        g = jax.grad(lambda x: quantize(x, 4, 1.0).sum())
        x = jnp.asarray([-1.5, -1.0, -0.3, 0.0, 0.3, 1.0, 1.0000001, 1.5])
        assert np.array_equal(np.asarray(g(x)), [0, 1, 1, 1, 1, 1, 0, 0])

    def test_value_and_grad_at_bound_in_both_precisions(self):
        for dtype in DTYPES:
            x = jnp.asarray([0.7, -0.7], dtype)
            v, gr = jax.value_and_grad(lambda x: quantize(x, 3, 0.7).sum())(x)
            assert gr.dtype == dtype
            assert np.array_equal(np.asarray(gr), [1, 1])
            assert float(v) == 0.0

    def test_zero_mode_has_zero_derivative_everywhere(self):
        g = jax.grad(lambda x: quantize(x, 4, 1.0, gradient="zero").sum())
        x = jnp.asarray([-1.5, -1.0, -0.3, 0.0, 0.3, 1.0, 1.5])
        assert np.array_equal(np.asarray(g(x)), np.zeros(7))

    def test_jvp_scales_tangent(self):
        _, t = jax.jvp(
            lambda x: quantize(x, 5, 2.0), (jnp.asarray([0.3, 3.0]),), (jnp.asarray([2.0, 2.0]),)
        )
        assert np.array_equal(np.asarray(t), [2.0, 0.0])

    def test_grad_through_a_rollout_is_nonzero_only_with_straight_through(self):
        env = FiniteResolution(task(), 4)
        env0 = FiniteResolution(task(), 4, gradient="zero")
        actions = jnp.full((env.horizon, env.action_dim), 0.3)

        def loss(e):
            return lambda a: -e.rollout(a)[1].sum()

        assert float(jnp.abs(jax.grad(loss(env))(actions)).max()) > 0.0
        assert float(jnp.abs(jax.grad(loss(env0))(actions)).max()) == 0.0


class TestTransformations:
    def test_jit_vmap_scan(self):
        # XLA may fold the division by the constant n, so a compiled level can differ from the
        # eager one by an ulp or two; the gates below hold under every transformation.
        a = jnp.linspace(-2.0, 2.0, 24).reshape(6, 4)
        ref = np.asarray(quantize(a, 5, 1.2))
        tol = 2 * ulp(ref, np.float64)

        def close(y):
            assert np.all(np.abs(np.asarray(y) - ref) <= tol)

        close(jax.jit(lambda x: quantize(x, 5, 1.2))(a))
        close(jax.vmap(lambda x: quantize(x, 5, 1.2))(a))
        close(jax.lax.scan(lambda c, x: (c, quantize(x, 5, 1.2)), 0.0, a)[1])
        # the half-step gate, exact bounds and idempotence under jit
        rng = np.random.default_rng(1)
        for bits in (2, 5, 16):
            for bound in (0.314, 1.2, 3.3):
                f = jax.jit(lambda x, bits=bits, bound=bound: quantize(x, bits, bound))
                x = jnp.asarray(probes(bound, 500, np.float64, rng))
                q = np.asarray(f(x))
                n = 2 ** (bits - 1) - 1
                err = np.abs(q - np.clip(np.asarray(x), -bound, bound))
                assert np.all(err <= bound / n / 2 + 4 * ulp(bound, np.float64))
                assert q[x == bound][0] == bound and q[x == -bound][0] == -bound
                assert np.array_equal(np.asarray(f(jnp.asarray(q))), q)
        # gradient under jit and scan
        g = jax.jit(
            jax.grad(
                lambda x: jax.lax.scan(lambda c, r: (c + quantize(r, 5, 1.2).sum(), 0), 0.0, x)[0]
            )
        )
        assert np.array_equal(np.asarray(g(a)), (np.abs(np.asarray(a)) <= 1.2).astype(float))

    def test_float32_without_x64(self):
        with x32():
            q = quantize(jnp.asarray([0.3, 1.2, -9.0], jnp.float32), 6, 1.2)
            assert q.dtype == jnp.float32
            assert float(q[1]) == np.float32(1.2) and float(q[2]) == -np.float32(1.2)


class TestValidation:
    @pytest.mark.parametrize("bits", [1, 0, 17, -3, 2.0, 3.5, "4", None, True, False])
    def test_invalid_bits(self, bits):
        with pytest.raises(ValueError, match="bits"):
            quantize(jnp.zeros(2), bits, 1.0)
        with pytest.raises(ValueError, match="bits"):
            FiniteResolution(task(), bits)

    @pytest.mark.parametrize("bound", [0.0, -1.0, float("inf"), float("nan")])
    def test_invalid_bound(self, bound):
        with pytest.raises(ValueError, match="bound"):
            quantize(jnp.zeros(2), 4, bound)

    def test_invalid_gradient(self):
        with pytest.raises(ValueError, match="gradient"):
            quantize(jnp.zeros(2), 4, 1.0, gradient="exact")
        with pytest.raises(ValueError, match="gradient"):
            FiniteResolution(task(), 4, gradient="exact")

    def test_numpy_integer_bits_accepted(self):
        assert np.array_equal(
            np.asarray(quantize(jnp.ones(1), np.int64(3), 1.0)),
            np.asarray(quantize(jnp.ones(1), 3, 1.0)),
        )


class TestWrapper:
    def test_spaces_unchanged(self):
        env = task()
        w = FiniteResolution(env, 4)
        assert (w.action_dim, w.action_bound, w.horizon) == (
            env.action_dim,
            env.action_bound,
            env.horizon,
        )

    def test_rollout_on_levels_is_bit_identical(self):
        env = task()
        key = jax.random.PRNGKey(3)
        raw = jax.random.uniform(
            key, (env.horizon, env.action_dim), minval=-env.action_bound, maxval=env.action_bound
        )
        for bits in (2, 3, 8, 16):
            on_levels = quantize(raw, bits, env.action_bound)
            ref_state, ref_r = env.rollout(on_levels, key)
            state, r = FiniteResolution(env, bits).rollout(on_levels, key)
            assert np.array_equal(np.asarray(r), np.asarray(ref_r))
            assert np.array_equal(
                np.asarray(state.qstate.to_jax()), np.asarray(ref_state.qstate.to_jax())
            )

    def test_off_levels_pulse_changes_the_rollout(self):
        env = task()
        a = jnp.full((env.horizon, env.action_dim), 0.37 * env.action_bound)
        _, r = env.rollout(a)
        _, rq = FiniteResolution(env, 2).rollout(a)
        assert not np.array_equal(np.asarray(r), np.asarray(rq))

    def test_step_under_jit(self):
        w = FiniteResolution(task(), 4)
        state, _ = w.reset(jax.random.PRNGKey(0))
        a = jnp.full((w.action_dim,), 0.4)
        _, ts = eqx.filter_jit(w.step)(state, a)
        _, ts2 = w.step(state, quantize(a, 4, w.action_bound))
        assert np.array_equal(np.asarray(ts.observation), np.asarray(ts2.observation))


class TestNestingWithControlErrors:
    """Both orders give their documented formula (u is what the inner environment receives)."""

    def kw(self):
        return {"amplitude_scale": Normal(0.05), "offset": Normal(0.02), "step_noise": Normal(0.03)}

    def test_converter_then_amplifier(self):
        env = task()
        bits, bound = 3, env.action_bound
        ce = ControlErrors(env, **self.kw())
        nested = FiniteResolution(ce, bits)
        key = jax.random.PRNGKey(11)
        state, _ = nested.reset(key)
        a = jnp.asarray([0.61 * bound])
        # formula: errors applied to the rounded command
        cstate, _ = ce.reset(key)
        expect, _ = ce.applied_action(cstate, quantize(a, bits, bound))
        got, _ = ce.applied_action(state.inner, quantize(a, bits, bound))
        assert np.array_equal(np.asarray(got), np.asarray(expect))
        # and the rollout equals the plain ControlErrors rollout of the rounded pulse
        acts = jnp.tile(a, (env.horizon, 1))
        _s1, r1 = nested.rollout(acts, key)
        _s2, r2 = ce.rollout(quantize(acts, bits, bound), key)
        assert np.array_equal(np.asarray(r1), np.asarray(r2))
        # the result is not on the levels (the errors act after rounding)
        u, _ = ce.applied_action(cstate, quantize(a, bits, bound))
        assert float(u[0]) not in set(
            np.asarray(quantize(jnp.linspace(-bound, bound, 999), bits, bound)).tolist()
        )

    def test_amplifier_then_converter(self):
        env = task()
        bits, bound = 3, env.action_bound
        fr = FiniteResolution(env, bits)
        nested = ControlErrors(fr, **self.kw())
        key = jax.random.PRNGKey(11)
        state, _ = nested.reset(key)
        acts = jnp.full((env.horizon, 1), 0.61 * bound)
        _s1, r1 = nested.rollout(acts, key)
        # formula: rounding applied to the clipped, error-affected command
        manual = []
        st = state
        for a in acts:
            u, _ = nested.applied_action(st, a)
            manual.append(quantize(u, bits, bound))
            st, _ = nested.step(st, a)
        _s2, r2 = env.rollout(jnp.stack(manual), key)
        assert np.array_equal(np.asarray(r1), np.asarray(r2))
        # every action that reached the environment lies on the levels
        for m in manual:
            assert np.array_equal(np.asarray(quantize(m, bits, bound)), np.asarray(m))

    def test_formulas_differ(self):
        env = task()
        bound = env.action_bound
        a = jnp.asarray([0.2 * bound])
        u, _ = apply_control_errors(a, None, None, jnp.asarray([0.1]), bound)
        assert float(quantize(u, 4, bound)[0]) != float(
            apply_control_errors(quantize(a, 4, bound), None, None, jnp.asarray([0.1]), bound)[0][0]
        )
