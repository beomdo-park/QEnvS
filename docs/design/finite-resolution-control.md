# Finite-resolution control amplitudes

Status: Implemented
Owner: @beomdo-park
Issue: #17

## Problem

Every task accepts continuous amplitudes. A waveform generator plays a finite set of levels.
`ControlErrors` covers gain, offset and noise, but not resolution.

## Decision

In `qenvs.wrappers.control`:

    quantize(action, bits, bound, *, gradient="straight_through") -> Array
    FiniteResolution(env, bits, *, gradient="straight_through")

- Levels: `n = 2^(bits - 1) - 1`, `k = round(c * n / bound)` for the clipped action `c`, and
  the level `k * bound / n`, except `sign(k) * bound` when `|k| = n`. Without that exception
  `k * bound / n` (and `round(c / step) * step`) misses the bound by one ulp for some bounds
  and can exceed it. Zero and
  both bounds are levels. This uses `2^bits - 1` codes: a grid of `2^bits` equally spaced points
  between the bounds has no zero, so the control could not be switched off. `bits` is an integer
  from 2 to 16; `bits = 2` is bang-off-bang.
- The action is clipped to the bound, then rounded to the nearest level. The full scale is the
  `action_bound` of the wrapped environment. Shape and bounds of the action space do not change.
- Gradient: rounding has zero derivative, so GRAPE would stop at its first step without an error.
  `"straight_through"` gives derivative 1 for `|x| <= bound` (the bound included, since
  bang-off-bang optima sit on it) and 0 outside; `"zero"` keeps the true one. `jnp.clip` gives
  0.5 at the bound, so the rule is written as a `jax.custom_jvp`. The straight-through value is
  an optimisation aid, not the gradient of the applied pulse.
- Order: `FiniteResolution(ControlErrors(env), bits)` rounds the command first and adds analogue
  errors afterwards, as a converter followed by an amplifier does. The reverse nesting rounds the
  noise away and is documented as wrong for this purpose.
- `quantize` is public so that an exported `Pulse` can hold the levels that were played.
- No task id changes: the wrapper is opt-in and applies to every task.

### Validation gates

- Error at most half a step plus 4 ulp; zero, both bounds and odd symmetry exact; `quantize`
  applied twice equals once; float32 and float64, every `bits` from 2 to 16, random bounds.
- A pulse already on the levels gives a bit-identical rollout with and without the wrapper.
- Forward value identical for both gradient modes; gradients match their definitions, including
  at the bound; works under
  `jit`, `vmap` and `scan`.
- Nesting with `ControlErrors` in both orders gives the two documented formulas.

### Exploratory numbers on the Landau-Zener task

Default `qubit/LandauZener-v0` (closed system, `B = 5`, `T = 5`, 25 steps), infidelity, from
`examples/finite_resolution_landau_zener.py`. "Rounded" is the best of three continuous optima
after rounding to the levels; "searched" is a coordinate search over the levels from the rounded
optima and five random level sequences, an upper bound on the discrete optimum. The first value
is seed 0; the range is over seeds 0 to 4.

| bits | rounded, seed 0 | rounded, seeds 0 to 4 | searched, seed 0 | searched, seeds 0 to 4 |
|---|---|---|---|---|
| 2 | 2.0e-2 | 2.0e-2 to 6.2e-1 | 8.0e-4 | 2.4e-4 to 8.0e-4 |
| 3 | 6.2e-3 | 5.1e-3 to 2.9e-2 | 7.4e-5 | 1.8e-5 to 8.4e-5 |
| 4 | 5.7e-3 | 1.9e-4 to 5.7e-3 | 2.3e-5 | 2.6e-6 to 3.1e-5 |
| 8 | 1.2e-6 | 1.2e-6 to 1.1e-5 | not run | not run |

At 2 to 4 bits the searched sequences are one to three orders of magnitude below the rounded
optima for every seed, so most of the loss comes from rounding a continuous optimum, not from the
levels. The rounded column changes by up to a factor 30 between seeds, so these rows support no
threshold or scaling statement.

## Out of scope

- Control lag and bandwidth (phase 9). With a first-order lag the amplitude changes inside a
  control step, while an environment step holds it constant, so lag needs sub-steps and cannot
  be another action transform.
- Discrete optimisers. Binary and discrete-valued quantum control is an established field
  (arXiv:2204.05773, arXiv:2106.10329), as is minimum-time control on a fixed time grid
  (arXiv:2211.09167). A study built on this wrapper has to start from those results.
- Time resolution (`dt` covers it), nonlinearity, glitches and per-channel bit depths.

## Implementation notes

- `bound` must be a positive finite Python float (it is a static value of the custom rule);
  `quantize` raises `ValueError` otherwise. `bits` accepts any integer type except `bool`.
- Under `jit` XLA folds the division by the constant `n`, so a compiled level can differ from the
  eager one by 1 to 2 ulp. The error, exact-bound and idempotence gates hold in both; the
  bit-identical rollout gate compares like with like (both sides compiled or both eager).
- The exploratory table was first computed with a separate NumPy script and unseeded starts. It
  is now produced by `examples/finite_resolution_landau_zener.py` through
  `FiniteResolution(task, bits).rollout`, with seeds, and reports the spread over five seeds. The
  earlier values lie inside the new ranges except two: 8-bit rounded (1.3e-5, the new range ends
  at 1.1e-5) and the searched 2- and 4-bit values (2.2e-3 and 5.2e-5), which lie above
  the new ranges; a search result is an upper bound, and the new ones are tighter.
- `gradient="zero"` is `jax.lax.stop_gradient` of the forward value.
