"""Pulse verification, stage 1 (docs/design/pulse-verification.md).

Gates of this stage: reference pulses pass every applicable check in float64 and float32 (no
false alarms), each injected error is flagged by the check named for it, and the overall
status is never ``pass`` when an applicable check did not run.
"""

from __future__ import annotations

import json
import os

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qenvs
from qenvs import cli, verify
from qenvs.pulses import Pulse, rad_per_ns_to_mhz
from qenvs.registry import registry
from qenvs.verify import CHECKS, NOT_IMPLEMENTED, verify_pulse

X64 = bool(jax.config.jax_enable_x64)
REFERENCE_TASKS = sorted(tid for tid, spec in registry.items() if spec.reference is not None)


def reference_pulse(task_id: str, **kwargs: object) -> Pulse:
    """The task's reference pulse with its objective recorded in the metadata."""
    env = qenvs.make(task_id, **kwargs)
    actions = jnp.clip(
        jnp.asarray(registry[task_id].reference(env)), -env.action_bound, env.action_bound
    )
    state, _ = env.rollout(actions)
    name = getattr(env, "reward", "fidelity")
    value = float(env.info(state)[name])
    return Pulse.from_actions(
        np.asarray(actions), env.dt, task_id=task_id, task_kwargs=kwargs, **{name: value}
    )


@pytest.fixture(scope="module")
def xgate() -> Pulse:
    return reference_pulse("transmon/XGate-v0")


def statuses(report: verify.VerificationReport) -> dict[str, str]:
    return {c.name: c.status for c in report.checks}


def with_metadata(p: Pulse, **changes: object) -> Pulse:
    meta = p.metadata
    meta.update(changes)
    return Pulse(p.samples, p.dt_ns, p.channels, p.units, meta)


# --------------------------------------------------------------------------- no false alarms
@pytest.mark.parametrize("task_id", REFERENCE_TASKS)
def test_reference_pulses_pass(task_id):
    report = verify_pulse(reference_pulse(task_id))
    assert report.status == "pass", report.to_dict()
    assert report.precision == ("float64" if X64 else "float32")
    expected = dict.fromkeys(CHECKS, "pass") | {"converter": "n/a"}
    assert statuses(report) == expected
    assert report.coverage == {"run": len(CHECKS) - 1, "applicable": len(CHECKS) - 1}
    assert all("tolerance_source" not in c.details for c in report.checks)


@pytest.mark.parametrize(
    ("task_id", "kwargs"),
    [
        ("qubit/StateTransfer-v0", {"gamma1": 0.1, "gamma_phi": 0.05}),
        ("transmon/XGate-v0", {"t1_us": 50.0, "t2_us": 40.0}),
    ],
)
def test_open_system_reference_pulses_pass(task_id, kwargs):
    """The Lindblad path (density matrix and superoperator) of the independent solver."""
    report = verify_pulse(reference_pulse(task_id, **kwargs))
    assert report.status == "pass", report.to_dict()
    assert report.check("solver").details["result"] in ("dm", "superop")


def test_padded_resampled_reference_passes():
    """Idle time under T1 changes the objective; recorded_value compares the unpadded part."""
    p = reference_pulse("transmon/XGate-v0", t1_us=5.0, t2_us=5.0).resample(1.0).pad(n_samples=40)
    report = verify_pulse(p)
    assert report.status == "pass", report.to_dict()
    rv = report.check("recorded_value")
    assert rv.details["compared_samples"] == 32
    assert rv.details["replayed_unpadded"] - rv.details["replayed_padded"] > 10 * rv.tolerance
    assert report.task_kwargs["horizon"] == 40
    assert report.task_kwargs["dt"] == 1.0


@pytest.mark.parametrize(
    "task_id",
    ["qubit/StateTransfer-v0", "battery/TwoLevel-v0", "qubit/LandauZener-v0", "transmon/XGate-v0"],
)
def test_random_pulses_pass_solver_and_grid(task_id):
    """No false alarm away from the optimum, where the objective is first-order sensitive."""
    env = qenvs.make(task_id)
    b = float(env.action_bound)
    a = np.random.default_rng(7).uniform(-b, b, (env.horizon, env.action_dim))
    report = verify_pulse(Pulse.from_actions(a, env.dt, task_id=task_id, task_kwargs={}))
    assert report.status == "pass", report.to_dict()


def test_report_is_json(xgate):
    out = json.loads(json.dumps(verify_pulse(xgate, bits=12).to_dict()))
    assert out["schema"] == verify.SCHEMA
    assert len(out["pulse"]["sha256"]) == 64
    assert out["not_implemented"] == list(NOT_IMPLEMENTED)
    assert {c["name"] for c in out["checks"]} == set(CHECKS)
    assert all(c["seconds"] >= 0 for c in out["checks"])


# --------------------------------------------------------------------------- error injection
@pytest.mark.parametrize(
    "task_id", ["transmon/XGate-v0", "qubit/StateTransfer-v0", "qubit/LandauZener-v0"]
)
def test_edited_recorded_value_fails(task_id):
    p = reference_pulse(task_id)
    report = verify_pulse(with_metadata(p, fidelity=p.metadata["fidelity"] - 1e-3))
    assert statuses(report)["recorded_value"] == "fail"
    assert report.status == "fail"


def test_dt_changed_in_task_kwargs_fails_record(xgate):
    report = verify_pulse(with_metadata(xgate, task_kwargs={"dt": 2.5}))
    rec = report.check("record")
    assert rec.status == "fail"
    assert any("dt" in s for s in rec.details["problems"])


@pytest.mark.parametrize(("unpadded", "words"), [(18, "horizon"), (30, "exceeds")])
def test_wrong_unpadded_length_fails_record(xgate, unpadded, words):
    padded = xgate.pad(n_samples=20)
    rec = verify_pulse(with_metadata(padded, unpadded_n_samples=unpadded)).check("record")
    assert rec.status == "fail"
    assert any(words in s for s in rec.details["problems"]), rec.details["problems"]
    assert not any("padded tail" in s for s in rec.details["problems"])


def test_wrong_resampling_record_fails(xgate):
    fine = xgate.resample(1.0)
    rec = verify_pulse(with_metadata(fine, resampled={"factor": 3, "from_dt_ns": 2.0}))
    problems = rec.check("record").details["problems"]
    assert any("from_dt_ns" in s for s in problems), problems


def test_units_mismatch_fails_record(xgate):
    wrong = Pulse(xgate.samples, xgate.dt_ns, xgate.channels, "dimensionless", xgate.metadata)
    problems = verify_pulse(wrong).check("record").details["problems"]
    assert any("units" in s for s in problems), problems


def test_stale_task_kwargs_raise_value_error(xgate):
    with pytest.raises(ValueError, match="task_kwargs"):
        verify_pulse(with_metadata(xgate, task_kwargs={"bogus": 1}))


def test_nonzero_padded_tail_fails_record(xgate):
    padded = xgate.pad(n_samples=20)
    samples = padded.samples.copy()
    samples[-1, 0] = 0.01
    tampered = Pulse(samples, padded.dt_ns, padded.channels, padded.units, padded.metadata)
    rec = verify_pulse(tampered).check("record")
    assert rec.status == "fail"
    assert any("padded tail" in s for s in rec.details["problems"])


def test_mhz_samples_labelled_rad_per_ns_fail_recorded_value(xgate):
    """MHz numbers stored as rad/ns with the recorded fidelity kept."""
    wrong = Pulse(
        rad_per_ns_to_mhz(xgate.samples), xgate.dt_ns, xgate.channels, xgate.units, xgate.metadata
    )
    report = verify_pulse(wrong)
    assert statuses(report)["recorded_value"] == "fail"


def test_coarse_integrator_over_a_spike_fails_solver():
    task = "qubit/StateTransfer-v0"
    env = qenvs.make(task, method=dq.method.Euler(dt=0.1))
    samples = np.zeros((env.horizon, 1))
    samples[10, 0] = env.action_bound
    p = Pulse.from_actions(samples, env.dt, task_id=task, task_kwargs={})
    report = verify_pulse(p, env)
    assert statuses(report)["solver"] == "fail"
    assert report.check("solver").details["env_method"] == "Euler"


def test_over_bound_samples_fail_bounds(xgate):
    samples = xgate.samples.copy()
    samples[3, 0] = 1.5 * qenvs.make("transmon/XGate-v0").action_bound
    report = verify_pulse(Pulse(samples, xgate.dt_ns, xgate.channels, xgate.units, xgate.metadata))
    b = report.check("bounds")
    assert b.status == "fail"
    assert b.details["samples_clipped_by_replay"] == 1


def test_float32_saturated_samples_pass_bounds(xgate):
    bound = qenvs.make("transmon/XGate-v0").action_bound
    samples = np.full_like(xgate.samples, float(np.float32(bound)))
    p = Pulse(samples, xgate.dt_ns, xgate.channels, xgate.units, xgate.metadata)
    assert verify_pulse(p, checks=["bounds"]).check("bounds").status == "pass"


def test_over_bound_samples_fail_bounds_on_landau_zener():
    p = reference_pulse("qubit/LandauZener-v0")
    samples = p.samples.copy()
    samples[0, 0] = 1.01 * qenvs.make("qubit/LandauZener-v0").action_bound
    tampered = Pulse(samples, p.dt_ns, p.channels, p.units, p.metadata)
    assert verify_pulse(tampered, checks=["bounds"]).check("bounds").status == "fail"


def test_converter_fails_at_low_resolution_and_passes_at_high(xgate):
    low = verify_pulse(xgate, bits=2, checks=["converter"]).check("converter")
    assert low.status == "fail"
    assert low.error > verify.CONVERTER_TOL
    high = verify_pulse(xgate, bits=16, checks=["converter"]).check("converter")
    assert high.status == "pass"
    assert high.details["on_levels"] is False


def test_non_finite_solver_result_is_an_error(xgate, monkeypatch):
    monkeypatch.setattr(
        verify, "_propagate", lambda env, samples, dt: np.full((3, 3), np.nan, dtype=complex)
    )
    report = verify_pulse(xgate)
    assert statuses(report)["solver"] == "error"
    assert report.status == "error"
    assert verify.EXIT_CODES[report.status] == 3


def test_non_finite_env_replay_is_an_error(xgate, monkeypatch):
    real_run = verify._run

    def nan_run(env, samples):
        state, _ = real_run(env, samples)
        nan_q = dq.asqarray(jnp.full(state.qstate.shape, jnp.nan, dtype=state.qstate.dtype))
        return state.__class__(qstate=nan_q, t=state.t, step=state.step, key=state.key), np.nan

    monkeypatch.setattr(verify, "_run", nan_run)
    report = verify_pulse(xgate, checks=["solver", "grid"])
    assert statuses(report) == {"solver": "error", "grid": "error"}
    assert report.status == "error"


# --------------------------------------------------------------------------- statuses
def test_subset_of_checks_is_incomplete(xgate):
    report = verify_pulse(xgate, checks=["bounds"])
    assert statuses(report) == {"bounds": "pass"}
    assert report.status == "incomplete"
    assert report.coverage == {"run": 1, "applicable": len(CHECKS) - 1}


def test_skipped_check_is_incomplete(xgate, monkeypatch):
    monkeypatch.setattr(verify, "MAX_DENSE_DIM", 1)
    report = verify_pulse(xgate)
    assert statuses(report)["solver"] == "skip"
    assert report.status == "incomplete"


def test_failure_outranks_incomplete_and_error_outranks_failure():
    ok = verify.CheckResult("record", "pass")
    bad = verify.CheckResult("bounds", "fail")
    err = verify.CheckResult("solver", "error")
    assert verify._overall([ok, bad], ["record", "bounds", "solver"]) == "fail"
    assert verify._overall([ok, bad, err], ["record", "bounds", "solver"]) == "error"
    assert verify._overall([ok], ["record", "bounds"]) == "incomplete"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"checks": []}, "empty"),
        ({"checks": ["truncation"]}, "not implemented"),
        ({"checks": ["nonsense"]}, "unknown"),
        ({"bits": 1}, "bits"),
        ({"converter_tol": -1.0}, "converter_tol"),
    ],
)
def test_invalid_arguments_raise(xgate, kwargs, match):
    with pytest.raises(ValueError, match=match):
        verify_pulse(xgate, **kwargs)


def test_pulse_without_task_needs_env(xgate):
    bare = Pulse(xgate.samples, xgate.dt_ns, xgate.channels, xgate.units, {})
    with pytest.raises(ValueError, match="task_id"):
        verify_pulse(bare)
    report = verify_pulse(bare, qenvs.make("transmon/XGate-v0"))
    assert report.task_id is None
    assert statuses(report)["recorded_value"] == "n/a"
    # the env's horizon and dt are replaced by the pulse's, so a finer, longer pulse is fine
    finer = Pulse(np.zeros((40, 2)), 1.0, xgate.channels, xgate.units, {})
    assert verify_pulse(finer, qenvs.make("transmon/XGate-v0")).status == "pass"


def test_channel_count_mismatch_raises(xgate):
    one = Pulse(xgate.samples[:, :1], xgate.dt_ns, ("I",), xgate.units, xgate.metadata)
    with pytest.raises(ValueError, match="channels"):
        verify_pulse(one)


def test_unknown_task_raises(xgate):
    with pytest.raises(KeyError):
        verify_pulse(with_metadata(xgate, task_id="transmon/NoSuchGate-v0"))


# --------------------------------------------------------------------------- command line
needs_x64 = pytest.mark.skipif(
    not X64 or os.environ.get("QENVS_TEST_X64", "1") == "0",
    reason="the command enables x64 for the whole process; float32 runs use the Python API",
)


def _cli(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr().out


@needs_x64
def test_cli_pass_fail_incomplete_exit_codes(xgate, tmp_path, capsys):
    good = tmp_path / "good.json"
    xgate.to_json(good)
    code, out = _cli(capsys, "verify-pulse", str(good), "--json")
    assert code == 0
    assert json.loads(out)["status"] == "pass"

    bad = tmp_path / "bad.json"
    with_metadata(xgate, fidelity=0.5).to_json(bad)
    code, out = _cli(capsys, "verify-pulse", str(bad), "--json")
    assert code == 3
    assert json.loads(out)["status"] == "fail"

    code, out = _cli(capsys, "verify-pulse", str(good), "--check", "bounds", "--json")
    assert code == 4
    assert json.loads(out)["status"] == "incomplete"

    code, out = _cli(capsys, "verify-pulse", str(good), "--bits", "12")
    assert code == 0
    assert "overall: pass" in out
    assert "converter" in out


@needs_x64
def test_cli_rejects_nan_and_missing_files(xgate, tmp_path, capsys):
    data = xgate.to_dict()
    data["samples"][0][0] = float("nan")
    path = tmp_path / "nan.json"
    path.write_text(json.dumps(data))
    code, out = _cli(capsys, "verify-pulse", str(path), "--json")
    assert code == 1
    assert json.loads(out)["error"]["code"] == "invalid_argument"
    assert "finite" in json.loads(out)["error"]["message"]

    code, out = _cli(capsys, "verify-pulse", str(tmp_path / "missing.json"), "--json")
    assert code == 1
    assert json.loads(out)["error"]["code"] == "invalid_argument"
