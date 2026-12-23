# Unitary-rewind task

Status: Proposed
Owner: @beomdo-park
Issue: #26

## Problem

In every released task a classical controller drives a quantum system. No task gives the
controller a quantum memory, and no task states which ability a score proves. Reversing an
unknown qubit rotation gives both: the best score of controllers without joint processing has a
certified upper bound, so a higher score is evidence of that ability.

## Decision

### Physics

Reference `R`, plant qubit `S`, memory `M1`, `M2`. `R` and `S` start in the Bell state
`(|00> + |11>)/sqrt(2)`, the memory in `|00>`. Each episode draws one rotation `U` from the Haar
measure on SU(2) and hides it.

An episode has `calls + 1` steps. Every step applies the controller's unitary to `S, M1, M2` and
then `U` to `S`. The last use of `U` belongs to the test: `R` and `S` are measured in the Bell basis
and the episode passes if the outcome is the initial state. No control, retry or selection follows.
The pass probability averaged over `U` is the entanglement fidelity with `U^-1`.

### Task

`rewind/Practice-v0`: `calls = 3`, two memory qubits, no failures.

| item | definition |
|---|---|
| action | 63 angles: one general unitary on `S, M1, M2` as a product of Pauli rotations |
| action range | angles are periodic, `action_bound = pi`, never clipped |
| observation | `step / (calls + 1)` |
| reward | 0 before the last step, then the sampled test result, 0 or 1 |
| `info` | `calls_used`; no score |

`step_unitary`, `rollout_unitaries` and `evaluate_unitaries` take 8 x 8 matrices and have the same
rank as the angle functions. A matrix that is not unitary fails the test. `evaluate` gives the exact
average over `U` and is for reporting. A result must name the parametrisation it used.

The general unitary was chosen over a fixed pattern of two-qubit gates. Four gates per step have 60
angles but reach only 45 local dimensions; the 63 rotations reach all 63.

### Information boundary

The policy may see observations and rewards. The state, the episode key and `evaluate` stay outside.
The functional API is a trusted interface and cannot enforce this, so the docs state it. Rotation,
test and policy use different branches of the key tree.

### Reference line

Every received qubit starts a group; every other quantum system belongs to one group; operations act
inside one group and only classical results pass between groups; exchange of positions is allowed.
Such controllers score at most 0.830971 with 3 calls and any memory. The proof uses 24 routes with 7
partial transposes each. The best controller for a fixed order of calls scores 0.933013.

A score above the line proves that group-local operations with classical communication cannot
reproduce the controller. It does not prove the use of a particular gate.

### Certificate

The dual coefficients ship as integers in package data (86 kB). `qenvs.certificates` rebuilds the
performance operator and tests all inequalities with NumPy eigenvalues and a margin far above
rounding errors. The published number is rounded up. No solver is a dependency.

### Tools

`Environment.pulse_controls` (default true) is false for this task. `ObservationModel`,
`ControlErrors`, `FiniteResolution` and `Pulse.from_actions` reject such tasks; `qenvs info`,
`qenvs run` and the golden snapshot branch on it. The registry does not change.

### Validation gates

1. The stored controllers reach the known optima 1/2 (1 call) and 0.933013 (3 calls).
2. The certificate holds and gives 0.830971. A lower bound, a changed sign, a missing cut and a
   missing route are rejected.
3. The stored gates that never touch the memory score 19/30.
4. The group average agrees with a quadrature of the Haar measure.
5. The environment agrees with a QuTiP simulation built gate by gate.
6. Sampled rewards agree with the exact probability.
7. Idle control gives `|tr U^4|^2 / 4`. The average does not change under a common basis change.
8. Everything a policy receives before the test is identical for different hidden rotations.
9. Angles shifted by `2 pi` give the same score; the parameter-shift rule is exact.
10. Matrices that are not unitary fail.
11. Mutations: inverse of `U` in the test, one call left out, reversed gate order.

## Out of scope

Learning algorithms, noise, failed calls, prices per call, pulses for the gates, other groups than
SU(2), changes to released tasks.

## Implementation notes

- With 2 calls the best score with two memory qubits is 0.7301, below the 0.75 for unlimited memory.
  The known optimum is therefore checked for 1 and 3 calls only.
- An external design review found that the first definition of joint processing did not cover a fresh
  entangled pair whose halves are used on both sides of a call. The group definition above replaces
  it; the bound did not change.
- A matrix may differ from a unitary by `UNITARY_TOL = 1e-4` per entry, which float32 needs. Stretching
  a matrix inside this tolerance raised the score by up to 4e-4. The environment now moves each
  accepted matrix to the nearest unitary with one Newton step, which leaves less than 1e-6.
- Gate 3 was a measure-and-rotate controller at first. That check never ran the environment, and its
  score (0.4583) is below what four fixed gates on `S` reach without any memory (0.6333), so the
  gates replaced it.
