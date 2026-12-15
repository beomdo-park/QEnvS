# Experiment with an AI agent

A lab session is one experiment that you and an AI agent share. The agent works through MCP
tools, you work in a browser page, and both change the same files: the system, the pulse, the
runs and the hypotheses. Every change is recorded with who made it and why, every number comes
from a stored simulation, and hypotheses are decided by the simulation.

```bash
pip install 'qenvs[mcp]'
qenvs lab new my-lab --task transmon/XGate-v0
qenvs lab view my-lab            # http://127.0.0.1:8795/
```

Connect an MCP client to the same directory, for example Claude Code:

```bash
claude mcp add qenvs -- qenvs mcp --lab my-lab
```

or in a client's JSON configuration:

```json
{"mcpServers": {"qenvs": {"command": "qenvs", "args": ["mcp", "--lab", "my-lab"]}}}
```

`qenvs mcp --lab my-lab --view 8795` starts the page in the same process.

## Working together

Ask the agent a physics question in the chat, for example "why does this X gate get worse when
I make it 8 ns long, and how do I fix it without making it longer?". The agent reads the
session, states hypotheses with predictions, changes the system or the pulse, runs simulations,
sweeps and optimisations, and tests each hypothesis on a stored run.

In the page you see each step as it happens. You can edit the system parameters or draw the
pulse, run it yourself, add a hypothesis, test one on the latest run, dispute one with a reason,
restore an earlier run, or post a note. The next time the agent reads the session it sees your
changes (`lab_status(since=...)` lists them by actor), so you can steer it without typing in the
chat.

## What the lab guarantees

- Each run is repeated with a second solver; the run record says whether the two agree within
  `1e-8` (double precision). The page marks a failed check.
- An operation that would produce an invalid environment (one level, a pulse of the wrong
  shape, an unknown task) is refused and changes nothing.
- A hypothesis verdict is computed from the run it is tested on, and the detail shows the
  measured value and the prediction.
- The agent cannot run code: it changes registered tasks, their parameters and pulses only.
  To study a new Hamiltonian, register it with `HamiltonianModel` and its checks first
  ([Bring your own Hamiltonian](custom-models.md)).

## Python

```python
from qenvs.lab import Lab

lab = Lab.create("my-lab", "transmon/XGate-v0")
lab.configure("human", kwargs={"horizon": 8, "dt": 1.0}, why="8 ns gate")
base = lab.run("human")["run"]
h = lab.hypothesize("human", "the error is under-rotation, not leakage",
                    metric="leakage", relation="<", value=0.01)["id"]
print(lab.test("human", h, base))
```

The files are plain JSON (`state.json`, `journal.jsonl`, `runs/`), so a session can be read,
archived or diffed with ordinary tools.
