"""``qenvs`` command line interface (no extra dependencies; ``--json`` on every command).

Designed to be read by humans and by coding agents alike::

    qenvs list --json
    qenvs info qubit/StateTransfer-v0 --json
    qenvs run qubit/StateTransfer-v0 --policy pi-pulse --json
    qenvs validate --json
    qenvs validate --model package.module:attr --json
    qenvs validate --model package.module:attr --reference package.module:ref_attr
    qenvs doctor --json
    qenvs verify-pulse pulse.json --bits 12 --json

Errors are reported as ``{"error": {"code": ..., "message": ...}}`` with exit code 1
when ``--json`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from qenvs import toolkit


def _emit(obj: object, as_json: bool, text: str) -> None:
    if as_json:
        json.dump(obj, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(text + "\n")


def _parse_kv(items: list[str] | None) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in items or []:
        if "=" not in item:
            msg = f"expected key=value, got {item!r}"
            raise argparse.ArgumentTypeError(msg)
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_list(args: argparse.Namespace) -> int:
    """List registered tasks."""
    tasks = toolkit.list_tasks()
    text = "\n".join(f"{t['id']:32s} {t['model']:24s} {t['description']}" for t in tasks)
    _emit(tasks, args.json, text)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Describe one task."""
    info = toolkit.task_info(args.task)
    lines = [f"{info['id']}  ({info['model']})", "", info["description"], "", "kwargs:"]
    lines += [f"  {k}: {v}" for k, v in info["kwargs"].items()]
    lines += ["", "defaults: " + json.dumps(info["defaults"]), "", "references:"]
    lines += [f"  - {r}" for r in info["references"]]
    _emit(info, args.json, "\n".join(lines))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Open-loop rollout with a reference policy."""
    out = toolkit.run_rollout(args.task, policy=args.policy, seed=args.seed, **_parse_kv(args.set))
    dt = f" dt={out['dt']}" if "dt" in out else ""
    text = (
        f"{out['task']} policy={out['policy']} horizon={out['horizon']}{dt}\n"
        f"return={out['return']:.6f}  final={json.dumps(out['final'])}"
    )
    if "exact_score" in out:
        text += f"\nexact pass probability of this policy: {out['exact_score']:.6f}"
    _emit(out, args.json, text)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Run physics checks and print errors vs tolerances."""
    if getattr(args, "reference", None) and not getattr(args, "model", None):
        msg = "--reference needs --model (the model to be checked against the reference)"
        raise ValueError(msg)
    if getattr(args, "model", None):
        model = toolkit.load_model(args.model)
        kwargs = {}
        if getattr(args, "reference", None):
            kwargs["reference"] = toolkit.load_model(args.reference)
        out = toolkit.validate_model(model, **kwargs)
    else:
        out = toolkit.validate()
    if getattr(args, "markdown", False):
        sys.stdout.write(toolkit.validation_markdown(out))
        return 0 if out["all_passed"] else 1
    names = [str(c["model"] or "TwoLevel") for c in out["checks"]]
    mw = max([14, *(len(n) for n in names)])
    rows = [f"{'model':{mw}s} {'check':32s} {'category':16s} {'error':>10s} {'tol':>8s}  status"]
    for c, model_name in zip(out["checks"], names, strict=True):
        status = "SKIP" if c["skipped"] else ("PASS" if c["passed"] else "FAIL")
        rows.append(
            f"{model_name:{mw}s} {c['name'][:32]:32s} {c['category'][:16]:16s} "
            f"{c['error']:10.2e} {toolkit.fmt_tol(c['tolerance']):>8s}  {status}"
        )
    n_ok = sum(1 for c in out["checks"] if c["passed"])
    rows.append(f"\n{n_ok}/{len(out['checks'])} passed, {out['n_skipped']} skipped")
    if any(c["name"] == "qutip_solver_cross_check" for c in out["checks"]):
        rows.append(f"note: {toolkit.SOLVER_ONLY_NOTE.replace('`', '')}")
    rows.append("")
    rows += [f"{k}: {v}" for k, v in out["environment"].items()]
    _emit(out, args.json, "\n".join(rows))
    return 0 if out["all_passed"] else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report installation health."""
    out = toolkit.doctor()
    lines = [f"{k}: {v}" for k, v in out["environment"].items()]
    lines += ["", "optional:"] + [f"  {k}: {v}" for k, v in out["optional"].items()]
    lines += ["", f"smoke: {out['smoke']}"]
    _emit(out, args.json, "\n".join(lines))
    return 0 if out["ok"] else 1


def cmd_verify_pulse(args: argparse.Namespace) -> int:
    """Replay a stored pulse and report each verification check."""
    from qenvs.verify import EXIT_CODES

    out = toolkit.verify_pulse_file(
        args.pulse, bits=args.bits, converter_tol=args.converter_tol, checks=args.check
    )
    pulse = out["pulse"]
    rows = [
        f"task: {out['task_id']}  objective: {out['objective']}  precision: {out['precision']}",
        f"samples: {pulse['n_samples']}  dt: {pulse['dt_ns']}  units: {pulse['units']}",
        "",
        f"{'check':16s} {'status':8s} {'error':>10s} {'tol':>8s}",
    ]
    for c in out["checks"]:
        err = "" if c["error"] is None else f"{c['error']:10.2e}"
        tol = "" if c["tolerance"] is None else toolkit.fmt_tol(c["tolerance"])
        rows.append(f"{c['name']:16s} {c['status']:8s} {err:>10s} {tol:>8s}")
        d = c["details"]
        for note in [d.get("reason"), *d.get("problems", []), *d.get("warnings", [])]:
            if note:
                rows.append(f"  {note}")
    cov, stage = out["coverage"], out["stage_coverage"]
    rows += [
        "",
        f"implemented checks: {out['stage_status']}  "
        f"({stage['run']}/{stage['applicable']} applicable checks run)",
        f"overall: {out['status']}  ({cov['run']}/{cov['applicable']} applicable checks run)",
        "pending (not implemented yet): " + (", ".join(out["pending"]) or "none"),
    ]
    _emit(out, args.json, "\n".join(rows))
    return EXIT_CODES[out["status"]]


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    from qenvs import __version__

    p = argparse.ArgumentParser(prog="qenvs", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"qenvs {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("list", help="list registered tasks")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("info", help="describe a task (physics, kwargs, references)")
    s.add_argument("task")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("run", help="open-loop rollout with a reference policy")
    s.add_argument("task")
    s.add_argument("--policy", choices=toolkit.POLICIES, default="pi-pulse")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--set", action="append", metavar="KEY=VALUE", help="task kwargs, e.g. --set gamma1=0.1"
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("validate", help="run physics validation checks and report errors")
    s.add_argument(
        "--model",
        metavar="PACKAGE.MODULE:ATTR",
        help="validate your own model with the generic checks instead of the built-in suite; "
        "ATTR is a qenvs Model instance or a zero-argument callable returning one",
    )
    s.add_argument(
        "--reference",
        metavar="PACKAGE.MODULE:ATTR",
        help="with --model: an independently built model of the intended physics; QuTiP "
        "integrates it and the result is compared with --model (check qutip_cross_check, "
        "the only generic check that can detect a wrong operator)",
    )
    fmt = s.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true")
    fmt.add_argument(
        "--markdown", action="store_true", help="Markdown report (as on the docs site)"
    )
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser(
        "verify-pulse",
        help="replay a stored pulse JSON file and verify it check by check",
        description=(
            "Exit code 0: pass, 1: invalid input, 2: usage error, 3: fail or error, 4: incomplete. "
            "While acceptance checks of the design are not implemented yet, a pulse that passes "
            "every implemented check is incomplete (exit 4) with stage_status pass."
        ),
    )
    s.add_argument("pulse", help="pulse JSON file (Pulse.to_json)")
    s.add_argument("--bits", type=int, help="converter resolution for the converter check")
    s.add_argument(
        "--converter-tol",
        type=float,
        help="largest objective loss after rounding to --bits levels (default 1e-4)",
    )
    s.add_argument(
        "--check",
        action="append",
        metavar="NAME",
        help="run only this check (repeatable); the overall status is then at best incomplete",
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_verify_pulse)

    s = sub.add_parser("doctor", help="check installation, backend and optional extras")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_doctor)
    return p


ERROR_CODES: dict[type[Exception], str] = {
    KeyError: "unknown_task",
    ValueError: "invalid_argument",
    argparse.ArgumentTypeError: "invalid_argument",
    toolkit.InvalidModelError: "invalid_model",
}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point (enables JAX x64 so reported errors reflect double precision)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, argparse.ArgumentTypeError, toolkit.InvalidModelError) as e:
        code = next(c for t, c in ERROR_CODES.items() if isinstance(e, t))
        msg = e.args[0] if e.args else str(e)
        if getattr(args, "json", False):
            json.dump({"error": {"code": code, "message": msg}}, sys.stdout)
            sys.stdout.write("\n")
        else:
            sys.stderr.write(f"error [{code}]: {msg}\n")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
