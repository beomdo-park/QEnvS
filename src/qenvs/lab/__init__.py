"""Shared experiment sessions for a person and an AI agent (see ``docs/guides/lab.md``).

``Lab`` holds the experiment and its history; ``qenvs lab view`` shows it in a local browser
page and ``qenvs mcp`` gives an MCP client (Claude Code, Codex, ...) the same operations. Only
core dependencies are needed except for the MCP server (``pip install 'qenvs[mcp]'``).
"""

from qenvs.lab.session import ACTORS, DEFAULT_TASK, Lab, LabError

__all__ = ["ACTORS", "DEFAULT_TASK", "Lab", "LabError"]
