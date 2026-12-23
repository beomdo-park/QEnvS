# Unitary rewind

Task id: `rewind/Practice-v0`. Environment: `qenvs.envs.UnitaryRewind`. Reference policy:
`qenvs.tasks.rewind.stored_controller`.

In the other tasks a classical controller drives a quantum system. Here the agent owns a quantum
memory. It must undo a qubit rotation it does not know, after using that rotation three times. The
best score without joint processing of quantum information has a certified upper bound, so a higher
score is evidence of that ability.

## Physics

The qubits are a reference $R$, the plant qubit $S$ and the memory $M_1, M_2$. $R$ and $S$ start in
$(\lvert 00\rangle + \lvert 11\rangle)/\sqrt 2$, the memory in $\lvert 00\rangle$. Every episode draws
one rotation $U$ from the Haar measure on SU(2) and hides it.

1. Each step applies the unitary of the action to $S, M_1, M_2$ and then $U$ to $S$.
2. After `calls + 1` steps $R$ and $S$ are measured in the Bell basis. The episode passes if they are
   in the initial state.

The first `calls` uses of $U$ are the calls. The last one belongs to the test: a controller that
applies $U^{-1}$ to its input restores the Bell state. The pass probability averaged over $U$ is
the entanglement fidelity with $U^{-1}$. There is no Hamiltonian, no solver and no unit of time.

## Task

| item | definition |
|---|---|
| action | 63 angles, one general unitary on $S, M_1, M_2$: a product of rotations $\exp(-i\theta_k P_k/2)$ over all Pauli strings in the order `IIX, IIY, ..., ZZZ` (the first acts first) |
| action range | the angles are periodic and are not clipped; `action_bound = pi` is half a period |
| observation | step number divided by the horizon |
| reward | 0, then the sampled test result (0 or 1) at the last step |
| `info` | `calls_used` |
| `calls` | uses of $U$ before the test, 1 to 4, default 3 |

`env.evaluate(actions)` is the exact pass probability averaged over $U$. It is for reporting, not for
learning. `step_unitary`, `rollout_unitaries` and `evaluate_unitaries` take the $8\times 8$ matrices
instead of the angles. A matrix that is not unitary fails the test.

```python
import jax, qenvs
from qenvs.tasks.rewind import stored_controller

env = qenvs.make("rewind/Practice-v0")
actions = stored_controller(env)
keys = jax.random.split(jax.random.PRNGKey(0), 1000)
rewards = jax.vmap(lambda k: env.rollout(actions, k)[1].sum())(keys)  # bits, one per episode
env.evaluate(actions)  # 0.933013
```

## Reference lines (3 calls)

| score | meaning |
|---|---|
| 0.4583 | measure three probes one by one, then rotate |
| 0.5000 | idle control: all angles zero, or no memory gate at all |
| 0.830971 | certified upper bound without joint processing, any memory size |
| 0.933013 | best known controller, equal to the known optimum for a fixed order of calls |

### What "without joint processing" means

- Every received qubit (the input and each returned qubit) starts its own group.
- Every other quantum system the controller prepares belongs to one group. Systems prepared in an
  entangled state belong to the same group, and a qubit sent out keeps the group it came from.
- Operations act inside one group. Between groups only classical results may be used. Two systems may
  exchange places (a SWAP); this does not change their groups.

The case of a fresh Bell pair shows why ancillas must be counted. Send one half into a call and
measure the returned qubit together with the kept half: this is joint processing, because the
returned qubit started a new group.

A score above 0.830971 proves that group-local quantum operations with classical communication cannot
reproduce the controller. It does not prove which gate was used, and it says nothing about the
learning algorithm.

### Proof of the bound

In every classical branch the controller's Choi operator is a product over the groups. Sent qubit $i$
belongs to one of the $i$ groups that exist at that time, which gives $1\cdot2\cdot3\cdot4 = 24$
routes. The partial transpose over any union of groups is therefore positive (7 cuts per route). With
$\Omega$ the performance operator, the certificate consists of $Y$ and $Z_{r,c} \ge 0$ with

$$
Y - \Omega - \sum_c T_c(Z_{r,c}) \ge 0 \quad\text{for every route } r ,
$$

and $\mathrm{tr}(Y C)$ has the same value for every causal controller $C$. Summing over the branches
gives the bound. `qenvs.certificates.check_rewind_certificate` rebuilds all matrices and tests the
192 inequalities with NumPy eigenvalues. The smallest one is $2.6\times10^{-11}$, well
above the rounding error of a $256\times256$ eigenvalue problem (about $10^{-13}$). The bound covers three
calls only.

The bound is a relaxation: the best controller without joint processing may score less. Idle control
already scores 0.5, so report scores against 0.5 and not against 0.

## Learning with rewards only

- The policy receives no signal during the episode, so this is an open-loop problem: one four-step
  controller is judged by one bit. The main metric is the number of episodes until the exact score
  first passes 0.830971.
- **Keep `EnvState` and the episode key away from the learner.** The state holds $U$ and the key
  regenerates it. With $U$ known, one local gate scores 1.
- Give the number of episodes including both sides of a parameter shift, and all seeds, also those
  that never pass the line.
- Name the parametrisation. With a parameter-shift learner and 4 million episodes, 13 of 24 runs
  passed the line when the learner multiplied small rotations onto the current matrices (scores 0.77
  to 0.92), and 1 of 12 when it changed the 63 angles (0.71 to 0.85). The learner settings were not
  tuned equally, so this is a warning and not a ranking.
- Use many seeds. The spread between seeds is as large as the distance to the line.
- For a claim from sampled episodes, use fresh episodes of a fixed policy and a one-sided confidence
  limit above the line.

## Validation

| check | reference |
|---|---|
| `one_call_optimum`, `three_call_optimum` | known optima $1/2$ and $(2+\sqrt3)/4$ |
| `no_joint_processing_bound` | all inequalities of the certificate |
| `measure_and_rotate_below_bound` | explicit controller without joint processing |
| `group_average_is_haar` | Euler-angle quadrature of the Haar measure, 3 and 4 calls |
| `sampled_reward` | 20000 sampled episodes against the exact probability |
| `idle_control` | $\lvert\mathrm{tr}\,U^4\rvert^2/4$ |
| `qutip_cross_check` | the same episodes built gate by gate in QuTiP |

`evaluate` averages over the 60 rotations of the icosahedral group. Its 120 unit quaternions are a
spherical 11-design and the score has degree `2 (calls + 1)`, so the average is exact up to 4 calls.

## Limits

- No noise, no failed calls, no gate count. One step may be any three-qubit unitary.
- Two memory qubits. The bound holds for any memory size, the stored controllers do not use more. With
  2 calls the best score we found is 0.7301, below the 0.75 that is possible with a larger memory.
- Amplitude errors, finite resolution, parameter randomisation, observation modes and pulse export
  reject the task: its actions are angles.

## References

- Yoshida, Soeda and Murao, Phys. Rev. Lett. 131, 120602 (2023),
  [arXiv:2209.02907](https://arxiv.org/abs/2209.02907): optimal scores and an exact protocol with 4
  calls.
- Mo et al., npj Quantum Information (2025), [arXiv:2403.03761](https://arxiv.org/abs/2403.03761):
  circuits for the same problem, trained with a loss that knows the target.
