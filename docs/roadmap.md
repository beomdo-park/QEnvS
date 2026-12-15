# Roadmap

| Phase | Deliverable | Validation gate | Status |
|---|---|---|---|
| 0 | Package skeleton, CI, PyPI trusted publishing, docs, `qubit/StateTransfer-v0` | Rabi / pi-pulse / decay / ergotropy tests green | done (2026-10-13) |
| 1 | `battery/TwoLevel-v0`: open qubit battery, thermal bath, energy or ergotropy reward (charging power reported in `info`) | analytic steady state, QuTiP cross-check | done (2026-10-13) |
| 2 | `battery/Dicke-v0`: N two-level systems + cavity (Dicke, Tavis-Cummings), permutation-symmetric solver for N up to ~50 | collective charging scaling vs. Ferraro et al. 2018; QuTiP cross-check (PIQS later) | done (2026-10-13), collective dissipators only |
| 3 | `transfer/LambdaSTIRAP-v0`: three-level state transfer with spontaneous emission | adiabatic STIRAP limit | done (2026-10-13) |
| 4 | Baselines: PPO (JAX, vmapped), PPO via SB3 quickstart, GRAPE via `jax.grad`; benchmark tables in docs (qubit transfer, battery charging with a provable optimum) | reproducible seeds, CI smoke run | done (2026-10-13), smoke-scale |
| 5 | v0.1.0 on PyPI, Zenodo DOI | release workflow, attestations | done (2026-10-14) |
| 6 | Practitioner features: transmon gate tasks in hardware units (`transmon/XGate-v0`, `transmon/SXGate-v0`), leakage-aware gate fidelity, bring-your-own Hamiltonian with generic checks, Gymnasium vector env, tutorial, jax up to 0.10, CI on Python 3.11 to 3.13, macOS and lowest dependencies | gate-fidelity closed forms, DRAG coefficient, QuTiP cross-check; mutation-tested generic checks | done (2026-10-14) |
| 7 | Two-qubit cross-resonance gate (`transmon/CRGate-v0`), Dicke battery with local dissipation (`battery/DickeLocal-v0`), pulse import and export (`qenvs.pulses`); realistic RL conditions: parameter randomisation, control errors, finite-shot observations, robust evaluation | closed forms, brute-force and QuTiP PIQS cross-checks, adversarial review round 5 and 6, mutation tests | 0.3.0 (2026-10-15) |
| 8 | Realistic control: `qubit/LandauZener-v0` ([design](design/landau-zener.md)), finite-resolution control amplitudes for every task ([design](design/finite-resolution-control.md)), independent pulse replay, gate tasks with probe-state observations, dissipation-rate randomisation, frame-consistent CR detuning randomisation | closed forms (asymptotic and finite-time Landau-Zener, bounded minimum time), QuTiP cross-check, released tasks unchanged | next |
| 9 | Two-transmon CZ gate, control response (bandwidth, lag), robust gate-control benchmarks | leakage-aware fidelity, conditional phase, convergence, independent reference | planned |
| 10 | Quantum thermodynamics: charger-battery systems beyond the Dicke cavity, work, heat and efficiency diagnostics | energy balance, thermodynamic consistency, analytic limits | planned |
| 11 | Computational studies built on the validated models: parameter scans, scaling analysis, new control protocols | literature comparison, independent validation, reproducible scripts; known results and new results reported separately | planned |
| 12 | Measurement instruments and feedback, non-Markovian baths, many-body models beyond permutation symmetry | separate architecture design and model-specific validation for each | long term |

## Experiments with AI agents

A second track, worked on alongside the physics phases: QEnvS as the place where a person and an
AI agent run one recorded experiment together on validated physics. The agent proposes
hypotheses, changes the system and the controls, simulates, analyses and proposes the next
experiment; the person watches, edits and disputes; the record says who did what and which
simulation every number comes from.

| Stage | Deliverable | Gate | Status |
|---|---|---|---|
| A1 | Lab sessions: shared session directory, MCP server, local view, runs with a second-solver check, sweeps, optimisation, exact parameter sensitivities, hypotheses decided from stored runs ([design](design/interactive-lab.md)) | refused edits change nothing; verdicts follow the stored numbers; an agent connected only through MCP completes an investigation | in review |
| A2 | Reproducible sessions: `qenvs lab verify` re-runs every cited run and compares it, a Markdown report whose numbers link to runs, a skill file that teaches agents the working loop, the view as an MCP App for hosts that render one | a verified session reproduces every cited number within the solver tolerance | planned |
| A3 | Your own physics in a session: `HamiltonianModel` systems with the generic checks run before first use, hardware constraints (finite resolution, control errors, response) as session settings | an unchecked or failing model is refused; constraints match the wrappers bit for bit | planned |
| A4 | Discovery mode: model identification against a hidden system (the agent proposes terms and fits them to simulated measurements, judged on held-out predictions), statistics for hypotheses over parameter distributions, known and new results kept apart | held-out prediction error, seeded repetitions, independent cross-check of any claimed new result | planned |
| A5 | Shared sessions and challenges: session bundles that anyone can verify locally, challenge sets with hidden systems, results tables built from verified bundles | every listed result passes `verify` from the bundle alone | long term |

Principles for this track: sessions are plain local files with explicit run ids and revisions;
every edit is validated before it is applied; verdicts and numbers come from stored simulations,
not from the agent or the person; the person's edits reach the agent through the session, not
only the chat; agents change registered physics, parameters and controls, and do not run their
own code inside QEnvS; nothing requires a hosted service or an account.

Phases are an order of work, not deadlines, and they do not fix version numbers (see
[Stability](stability.md)). A publication is not a release gate.

Stochastic master equations (measurement feedback) and many-body models beyond permutation
symmetry stay out of scope until phase 12; whether that phase ships in 0.x is decided in its
architecture design. Out of scope for v0.x: pulse-level hardware
backends.
