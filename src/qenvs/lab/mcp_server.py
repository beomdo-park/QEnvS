"""MCP server for a lab session (``qenvs mcp --lab DIR``; needs ``pip install 'qenvs[mcp]'``).

Every tool is a :class:`~qenvs.lab.Lab` operation with ``actor="agent"``. The person works on the
same session in the local view (``--view PORT`` starts it in this process, or run
``qenvs lab view DIR`` separately); ``lab_status(since=...)`` shows the agent what the person
changed. The server runs no code an agent sends: it only changes registered physical tasks,
their parameters and pulses.
"""

from __future__ import annotations

from typing import Any

from qenvs import toolkit
from qenvs.lab.session import Lab

INSTRUCTIONS = """\
You share a quantum-control experiment with a person who watches and edits it in a browser.
Work as a careful experimental physicist:
1. Call lab_status (pass since=<last revision you saw>) before acting; read events by the human
   first: they may have changed the system, the pulse, or disputed a hypothesis.
2. Before an experiment, state a hypothesis with lab_hypothesize and a prediction the lab can
   decide (metric relation value, metric relation baseline_run, or trend for a sweep).
3. Change one thing at a time (lab_configure, lab_set_pulse), then lab_run, lab_sweep,
   lab_sensitivity or lab_optimize. Every number you report must cite its run id.
4. Decide hypotheses only with lab_test on a run; never declare a result supported yourself.
   Check run.check.passed (solver agreement) before trusting a run.
5. Explain what you learned in one or two sentences with lab_note, propose the next experiment,
   and stop when the person should decide. Use lab_fork to go back to an earlier run.
Units and parameter ranges are in lab_status (units, kwarg_help, model_parameters).
"""


def build_server(lab: Lab) -> Any:
    """The MCP server object with one tool per lab operation (not started)."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("qenvs-lab", instructions=INSTRUCTIONS)
    A = "agent"

    @server.tool()
    def lab_status(since: int | None = None) -> dict[str, Any]:
        """Current experiment, units, recent runs, hypotheses; with since, the events after it."""
        return lab.status(since)

    @server.tool()
    def lab_configure(
        task: str | None = None,
        kwargs: dict[str, Any] | None = None,
        replace: bool = False,
        why: str = "",
    ) -> dict[str, Any]:
        """Change the physical system: a registered task id and/or its kwargs (merged)."""
        return lab.configure(A, task, kwargs, replace=replace, why=why)

    @server.tool()
    def lab_set_pulse(
        shape: str,
        samples: list[list[float]] | None = None,
        area: float = 3.141592653589793,
        sigma_fraction: float = 0.25,
        drag_beta: float = 0.0,
        channel: int = 0,
        factor: float = 1.0,
        why: str = "",
    ) -> dict[str, Any]:
        """Replace the pulse.

        Shapes: reference, zero, gaussian (area, sigma_fraction, drag_beta, channel), scale
        (factor, channel or -1 for all) or samples (array horizon x channels).
        """
        return lab.set_pulse(
            A,
            shape,
            samples=samples,
            area=area,
            sigma_fraction=sigma_fraction,
            drag_beta=drag_beta,
            channel=channel,
            factor=factor,
            why=why,
        )

    @server.tool()
    def lab_run(label: str = "", why: str = "") -> dict[str, Any]:
        """Simulate the current pulse; final diagnostics and a second-solver agreement check."""
        return lab.run(A, label=label, why=why)

    @server.tool()
    def lab_sweep(
        parameter: str, values: list[float], label: str = "", why: str = ""
    ) -> dict[str, Any]:
        """Final diagnostics while one task kwarg (or amplitude_scale) takes up to 41 values."""
        return lab.sweep(A, parameter, values, label=label, why=why)

    @server.tool()
    def lab_optimize(
        steps: int = 200,
        learning_rate: float | None = None,
        robust: dict[str, list[float]] | None = None,
        label: str = "",
        why: str = "",
    ) -> dict[str, Any]:
        """Gradient ascent on fidelity from the current pulse; robust = {param: values} averages."""
        return lab.optimize(
            A, steps=steps, learning_rate=learning_rate, robust=robust, label=label, why=why
        )

    @server.tool()
    def lab_sensitivity(label: str = "", why: str = "") -> dict[str, Any]:
        """Exact dF/d(model parameter) and per-sample pulse gradients of the current experiment."""
        return lab.sensitivity(A, label=label, why=why)

    @server.tool()
    def lab_hypothesize(
        statement: str,
        metric: str,
        relation: str | None = None,
        value: float | None = None,
        baseline_run: str | None = None,
        trend: str | None = None,
    ) -> dict[str, Any]:
        """Record a hypothesis with a prediction lab_test can decide from one run."""
        return lab.hypothesize(
            A,
            statement,
            metric=metric,
            relation=relation,
            value=value,
            baseline_run=baseline_run,
            trend=trend,
        )

    @server.tool()
    def lab_test(hypothesis: str, run: str) -> dict[str, Any]:
        """Decide a hypothesis on a stored run; the lab computes the verdict."""
        return lab.test(A, hypothesis, run)

    @server.tool()
    def lab_dispute(hypothesis: str, reason: str) -> dict[str, Any]:
        """Object to a hypothesis or its verdict."""
        return lab.dispute(A, hypothesis, reason)

    @server.tool()
    def lab_fork(run: str, why: str = "") -> dict[str, Any]:
        """Restore the system and pulse of an earlier run."""
        return lab.fork(A, run, why=why)

    @server.tool()
    def lab_note(text: str) -> dict[str, Any]:
        """Write a short note to the shared journal (what you learned, what you propose)."""
        return lab.note(A, text)

    @server.tool()
    def lab_get_run(run: str) -> dict[str, Any]:
        """The full stored record of a run, sweep, optimisation or sensitivity."""
        return lab.run_record(run)

    @server.tool()
    def list_tasks() -> list[dict[str, object]]:
        """Registered physical tasks that lab_configure accepts."""
        return toolkit.list_tasks()

    return server
