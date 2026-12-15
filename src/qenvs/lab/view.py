"""Local browser view of a lab session (standard library only).

``serve(lab, port)`` serves ``static/index.html`` and a small JSON API on 127.0.0.1:

* ``GET /api/status?since=N``: :meth:`Lab.status`
* ``GET /api/run/<id>``: a stored run
* ``POST /api/op``: ``{"op": name, "args": {...}}``, run as ``actor="human"``

Only loopback is served: the page can change the experiment, so it is not exposed to a network.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse

from qenvs.lab.session import Lab, LabError

#: Operations the page may call, all as the human actor.
HUMAN_OPS = (
    "configure",
    "set_pulse",
    "run",
    "sweep",
    "optimize",
    "sensitivity",
    "hypothesize",
    "test",
    "dispute",
    "fork",
    "note",
)


def _handler(lab: Lab) -> type[BaseHTTPRequestHandler]:
    page = resources.files("qenvs.lab").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj).encode())

        def do_GET(self) -> None:
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, page, "text/html; charset=utf-8")
                elif url.path == "/api/status":
                    since = parse_qs(url.query).get("since", [None])[0]
                    self._json(200, lab.status(None if since is None else int(since)))
                elif url.path.startswith("/api/run/"):
                    self._json(200, lab.run_record(url.path.rsplit("/", 1)[1]))
                else:
                    self._json(404, {"error": "not found"})
            except (LabError, ValueError) as e:
                self._json(400, {"error": str(e)})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/op":
                self._json(404, {"error": "not found"})
                return
            # a page from another origin must not drive the session
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin is not None and urlparse(origin).netloc != host:
                self._json(403, {"error": "cross-origin request refused"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                op, args = req.get("op"), dict(req.get("args") or {})
                if op not in HUMAN_OPS:
                    raise LabError(f"op must be one of {HUMAN_OPS}")
                self._json(200, getattr(lab, op)("human", **args))
            except (LabError, ValueError, TypeError) as e:
                self._json(400, {"error": str(e)})

    return Handler


def make_server(lab: Lab, port: int = 8795) -> ThreadingHTTPServer:
    """An HTTP server for ``lab`` on 127.0.0.1:``port`` (0 picks a free port); not started."""
    return ThreadingHTTPServer(("127.0.0.1", port), _handler(lab))


def serve(lab: Lab, port: int = 8795, *, background: bool = False) -> ThreadingHTTPServer:
    """Serve the view; with ``background`` in a daemon thread (used by ``qenvs mcp --view``)."""
    server = make_server(lab, port)
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    else:
        server.serve_forever()
    return server
