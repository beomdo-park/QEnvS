"""Lab sessions: shared state, validation before change, recorded runs and decided hypotheses."""

import json
import math
import threading
import urllib.request

import pytest

from qenvs.lab import Lab, LabError
from qenvs.lab.view import make_server


@pytest.fixture
def lab(tmp_path):
    return Lab.create(tmp_path / "s", "transmon/XGate-v0")


def test_reference_run_is_recorded_with_a_solver_check(lab):
    out = lab.run("agent", label="reference")
    assert 1 - out["final"]["fidelity"] < 1e-4
    assert out["check"]["passed"], out["check"]
    rec = lab.run_record(out["run"])
    assert rec["kind"] == "run" and rec["task"] == "transmon/XGate-v0"
    assert len(rec["trajectory"]["t"]) == 17 and rec["provenance"]["qenvs"]
    ev = lab.journal()[-1]
    assert ev["actor"] == "agent" and ev["op"] == "run" and ev["run"] == out["run"]


def test_status_since_shows_the_other_actor(lab):
    rev = lab.status()["revision"]
    lab.set_pulse("human", "scale", factor=1.5, channel=-1, why="stronger drive")
    events = lab.status(since=rev)["events_since"]
    assert [e["actor"] for e in events] == ["human"]
    assert events[0]["args"]["why"] == "stronger drive"


def test_invalid_edits_change_nothing(lab):
    before = (lab.path / "state.json").read_text()
    with pytest.raises(LabError):
        lab.configure("agent", kwargs={"levels": 1})
    with pytest.raises(LabError):
        lab.set_pulse("agent", "samples", samples=[[0.0, 0.0]])
    with pytest.raises(LabError):
        lab.configure("robot", kwargs={"levels": 2})
    with pytest.raises(LabError):
        lab.configure("agent", task="no/Such-v0")
    assert (lab.path / "state.json").read_text() == before


def test_two_level_system_has_no_leakage(lab):
    lab.configure("agent", kwargs={"levels": 2})
    out = lab.run("agent")
    assert out["final"]["leakage"] < 1e-9


def test_hypothesis_is_decided_by_the_lab(lab):
    base = lab.run("agent")["run"]
    h = lab.hypothesize(
        "agent", "a stronger drive leaks more", metric="leakage", relation=">", baseline_run=base
    )["id"]
    lab.set_pulse("agent", "scale", factor=1.6, channel=0)
    strong = lab.run("agent")["run"]
    v = lab.test("human", h, strong)
    # the verdict follows the stored numbers, not the expectation (here leakage falls)
    leak = [lab.run_record(r)["final"]["leakage"] for r in (base, strong)]
    assert v["verdict"] == ("supported" if leak[1] > leak[0] else "refuted"), v
    assert lab.run_record(strong)["final"]["leakage"] == pytest.approx(leak[1])
    h2 = lab.hypothesize(
        "agent", "fidelity rises", metric="fidelity", relation=">", baseline_run=base
    )["id"]
    assert lab.test("agent", h2, strong)["verdict"] == "refuted"
    lab.dispute("human", h2, "the comparison changed two things")
    assert lab.status()["hypotheses"][1]["status"] == "disputed"


def test_sweep_and_trend(lab):
    out = lab.sweep("agent", "amplitude_scale", [1.0, 1.2, 1.4])
    assert len(out["metrics"]["fidelity"]) == 3
    h = lab.hypothesize(
        "agent", "overdrive lowers fidelity", metric="fidelity", trend="decreasing"
    )["id"]
    assert lab.test("agent", h, out["run"])["verdict"] == "supported"
    with pytest.raises(LabError):
        lab.sweep("agent", "horizon", [8, 16])


def test_optimize_improves_and_fork_restores(lab):
    lab.set_pulse("agent", "gaussian", area=math.pi * 0.8, sigma_fraction=0.25)
    worse = lab.run("agent")
    out = lab.optimize("agent", steps=60)
    assert out["best"] > worse["final"]["fidelity"] + 1e-3
    lab.fork("human", worse["run"])
    again = lab.run("human")
    assert again["final"]["fidelity"] == pytest.approx(worse["final"]["fidelity"], abs=1e-9)


def test_sensitivity_names_declared_parameters(lab):
    out = lab.sensitivity("agent")
    assert set(out["parameter_gradient"]) == {"detuning_ghz", "anharmonicity_ghz"}
    assert all(math.isfinite(v) for v in out["parameter_gradient"].values())


def test_view_api_acts_as_human(lab):
    server = make_server(lab, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read()
        assert b"QEnvS Lab" in page
        req = urllib.request.Request(
            base + "/api/op",
            data=json.dumps({"op": "note", "args": {"text": "why does leakage grow?"}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req).read()
        assert lab.journal()[-1]["actor"] == "human"
        bad = urllib.request.Request(
            base + "/api/op",
            data=b'{"op": "note", "args": {}}',
            headers={"Origin": "http://evil.example"},
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 403
    finally:
        server.shutdown()


def test_mcp_server_exposes_every_operation(lab):
    pytest.importorskip("mcp")
    import asyncio

    from qenvs.lab.mcp_server import build_server

    tools = {t.name for t in asyncio.run(build_server(lab).list_tools())}
    assert {
        "lab_status",
        "lab_run",
        "lab_hypothesize",
        "lab_test",
        "lab_optimize",
        "lab_sweep",
        "lab_sensitivity",
        "lab_fork",
        "lab_dispute",
    } <= tools
