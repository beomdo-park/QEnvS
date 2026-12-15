# Shared lab session for a person and an AI agent

Status: Implemented
Owner: @beomdo-park
Issue: #19

## Problem

The CLI lets an agent list, run and validate tasks, but each call is stateless. An
investigation (why a short transmon X gate fails, which fix works, how robust the fix is) needs
one experiment that a person and an agent both read and change, with every number traceable to
a stored simulation and every claim decided by the simulation rather than by whoever made it.

## Decision

### Session

`qenvs.lab.Lab` manages a directory:

- `state.json`: the current system (a registered task id and its kwargs), the pulse (an array
  `horizon x channels` in the task's action units), hypotheses and a revision number.
- `journal.jsonl`: one line per change with `revision`, `actor` (`human` or `agent`), `op`,
  arguments (including a free-text `why`), a one-line summary and the run id it produced.
- `runs/<id>.json`: the full record of each simulation (task, kwargs, pulse, trajectory or
  sweep table, solver check, package versions).

Every operation validates its arguments and the resulting environment before it writes
anything; a refused operation raises `LabError` (a `ValueError`) and leaves the files
unchanged. Writes are atomic and serialised by a file lock, so the agent and the view can act
on the same directory. `status(since=N)` returns the current state and the journal events after
revision N; this is how each side sees what the other changed.

### Operations

| Operation | Effect |
|---|---|
| `configure` | change task and kwargs (merged or replaced); a new pulse shape resets the pulse |
| `set_pulse` | reference, zero, gaussian (area, width, DRAG), scale, or explicit samples |
| `run` | simulate; final diagnostics, trajectory, solver agreement check |
| `sweep` | one kwarg or `amplitude_scale`, at most 41 values; `horizon` is refused |
| `optimize` | gradient ascent on fidelity from the current pulse, at most 2000 steps, optionally averaged over up to 9 values of one parameter |
| `sensitivity` | exact gradient of fidelity with respect to the model's declared parameters and the pulse samples |
| `hypothesize`, `test`, `dispute` | a prediction in a form the lab can decide, the computed verdict, an objection |
| `fork`, `note` | restore the system and pulse of a run; a journal note |

Physics is unchanged: runs use the registered task's environment. The solver check repeats each
run with a second method (Expm against Tsit5 with `rtol=1e-10`) and reports the largest
difference in the final diagnostics against a tolerance of `1e-8` in double precision and
`1e-4` in single precision; the CLI enables double precision.

### Hypotheses

A hypothesis carries a prediction: `metric relation value`, `metric relation baseline_run`
(compared with the same metric of a stored run) or a `trend` over a sweep. `test` reads the
stored run and records `supported` or `refuted` with the numbers; neither actor can set a
verdict. `dispute` adds a reason and marks the hypothesis `disputed` until it is tested again.

### Interfaces

- `qenvs mcp --lab DIR [--view PORT]`: an MCP server over stdio (Python SDK `mcp>=2.3,<3`,
  optional extra `qenvs[mcp]`). One tool per operation, all acting as `agent`, plus
  `lab_get_run` and `list_tasks`. The server instructions describe the working loop: read the
  status, state a hypothesis, change one thing, run, test, note.
- `qenvs lab new DIR` and `qenvs lab view DIR [--port]`: a page served by the standard library
  on 127.0.0.1, acting as `human`. POST requests whose `Origin` does not match the host are
  refused.

### Validation gates

`tests/test_lab.py`: reference X gate within `1e-4` of unit fidelity with a passing solver
check; two levels give zero leakage; refused edits leave `state.json` byte-identical; verdicts
follow the stored numbers; sweep trends; optimisation improves a mis-calibrated pulse and fork
restores it exactly; sensitivity names the declared parameters; the view acts as `human` and
rejects a foreign origin; the MCP server lists every operation when the extra is installed.

## Out of scope

- Hosted or multi-user services, accounts, authentication beyond loopback binding.
- Running code sent by an agent. New physics enters through registered tasks or
  `HamiltonianModel` in Python, with its own validation.
- MCP Apps rendering inside a chat client, and a skill file for agents; possible later.
- Long operations in the background: an optimisation holds the session lock, so the other side
  waits until it finishes.

## Implementation notes

- A demonstration with a general-purpose model connected only through the MCP tools ran the
  transmon X investigation end to end, including a person disputing a hypothesis in the view
  and the agent revising its explanation in the next round. It found and recorded one wording
  problem: a refuted verdict printed `value > reference` as if it were the observed relation;
  verdict details now read `metric = x, predicted <relation> <reference>`.
