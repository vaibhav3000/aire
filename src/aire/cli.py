"""The aire command.

    aire init [DIR] [--force]                          scaffold a starter project
    aire run --sut MODULE:CLASS --dataset D            run your system and evaluate the run
    aire gate BASELINE CANDIDATE [aire-gate options]   the CI regression gate
    aire report BASELINE CANDIDATE --out diff.html     the HTML diff report
    aire markdown GATE_JSON --out comment.md           the PR comment body
    aire pr-comment --repo O/R --pr N --body-file F    create or update the sticky comment
    aire pr-check --base-exit N --self-exit N GATE_JSON  decide the PR evaluation check
    aire otel-export RUN_DIR --jsonl F | --endpoint U  traces as OpenTelemetry GenAI spans
    aire otel-ingest SPANS --dataset D --out RUN_DIR   OpenTelemetry traces as an aire run

Exit codes follow aire-gate: 0 success, 1 regression (gate only), 2 bad input.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .ci.github import GitHubAPI, GitHubError, HeadMismatch, upsert_sticky_comment
from .ci.pr_check import decide
from .evaluator.engine import EvaluationEngine, add_citation_warning, write_eval_results
from .llm.base import SystemUnderTest
from .regression.compare import compare_runs
from .regression.gate import run_gate
from .report.html import render_comparison_report
from .report.markdown import render_gate_markdown
from .runner.dataset import load_eval_dataset
from .runner.runner import ExperimentRunner, RunnerConfig
from .scaffold import ScaffoldExistsError, write_scaffold
from .telemetry.otlp_json import read_jsonl, spans_to_traces, write_jsonl
from .tracing.storage import RunStore, atomic_write_text, load_run_traces

EXIT_OK, EXIT_USAGE = 0, 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aire", description="AI Reliability and Evaluation Engine"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="scaffold a starter project: my_app.py, eval.jsonl, corpus/")
    init.add_argument("directory", type=Path, nargs="?", default=Path("."))
    init.add_argument("--force", action="store_true", help="overwrite existing starter files")

    run = sub.add_parser("run", help="run your system over an eval set and evaluate the run")
    run.add_argument(
        "--sut",
        required=True,
        metavar="MODULE:CLASS",
        help="a SystemUnderTest class (or zero-argument factory), imported from the "
        "current directory, e.g. my_app:MyApp",
    )
    run.add_argument("--dataset", type=Path, required=True, help="the JSONL eval set")
    run.add_argument(
        "--corpus", type=Path, default=None, help="folder of <id>.md documents (for groundedness)"
    )
    run.add_argument("--out", type=Path, default=Path("runs"), help="runs folder (default: runs)")
    run.add_argument(
        "--name",
        default=None,
        help="write the run to OUT/NAME instead of OUT/<run id> (must not exist yet)",
    )
    run.add_argument(
        "--timeout", type=float, default=30.0, metavar="S", help="seconds per case (default: 30)"
    )

    gate = sub.add_parser("gate", help="fail when a candidate run regresses (see aire-gate --help)")
    gate.add_argument("args", nargs=argparse.REMAINDER)

    report = sub.add_parser("report", help="render the HTML diff report for two evaluated runs")
    report.add_argument("baseline", type=Path)
    report.add_argument("candidate", type=Path)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--title", default=None)
    report.add_argument("--ignore", action="append", default=[], metavar="METRIC")

    markdown = sub.add_parser("markdown", help="render a gate report (JSON) as the PR comment")
    markdown.add_argument("gate_json", type=Path)
    markdown.add_argument("--out", type=Path, required=True)
    markdown.add_argument("--title", required=True)
    markdown.add_argument("--details-url", default=None)

    comment = sub.add_parser("pr-comment", help="create or update the sticky PR comment")
    comment.add_argument("--repo", required=True, help="owner/name")
    comment.add_argument("--pr", type=int, required=True)
    comment.add_argument("--body-file", type=Path, required=True)
    comment.add_argument("--head-sha", default=None, help="only post if the PR head is this commit")
    comment.add_argument("--api-url", default="https://api.github.com")

    check = sub.add_parser("pr-check", help="decide the PR evaluation check from both gates")
    check.add_argument("gate_json", type=Path, help="the base gate's --report (may be absent)")
    check.add_argument("--base-exit", default="", help="exit code of the gate against the base")
    check.add_argument("--self-exit", default="", help="exit code of the gate against the PR")

    export = sub.add_parser("otel-export", help="export a run's traces as OpenTelemetry spans")
    export.add_argument("run_dir", type=Path)
    target = export.add_mutually_exclusive_group(required=True)
    target.add_argument("--jsonl", type=Path, help="write OTLP JSON lines (no extra needed)")
    target.add_argument("--endpoint", help="OTLP/HTTP traces endpoint (needs aire[otel])")
    export.add_argument(
        "--capture-content", action="store_true", help="include answers and tool arguments"
    )
    export.add_argument("--service-name", default="aire")

    ingest = sub.add_parser("otel-ingest", help="turn OTLP JSON lines into an evaluated aire run")
    ingest.add_argument("spans", type=Path)
    ingest.add_argument("--dataset", type=Path, required=True)
    ingest.add_argument("--out", type=Path, required=True, help="run directory to create")
    ingest.add_argument("--corpus-dir", type=Path, default=None)
    ingest.add_argument("--run-id", default=None)
    return parser


class UsageError(Exception):
    """Bad input to a command: reported on stderr, exit code 2."""


def _init(args: argparse.Namespace) -> int:
    try:
        written = write_scaffold(args.directory, force=args.force)
    except ScaffoldExistsError as exc:
        raise UsageError(str(exc)) from exc
    for path in written:
        print(f"wrote {path}")
    cd = [] if args.directory == Path(".") else [f'cd "{args.directory}"']
    command = "aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus"
    steps = [
        *cd,
        f"{command} --name baseline",
        f"{command} --name candidate",
        "aire gate runs/baseline runs/candidate --ignore latency_ms",
    ]
    print("\nnext commands (change my_app.py between the two runs to compare versions):")
    for step in steps:
        print(f"  {step}")
    print("guide: https://github.com/vaibhav3000/aire/blob/main/docs/USING_AIRE.md")
    return EXIT_OK


def _load_sut(spec: str) -> SystemUnderTest:
    """Import MODULE:CLASS and build the system under test.

    The caller puts the working folder on sys.path (see _run).
    """
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise UsageError(f"--sut must look like module:Class, got {spec!r}")
    importlib.invalidate_caches()  # the module may have been written moments ago
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # anything the user's module raises on import is bad input
        raise UsageError(
            f"cannot import {module_name!r} from {Path.cwd()}: {type(exc).__name__}: {exc}"
        ) from exc
    target = getattr(module, attr, None)
    if target is None:
        raise UsageError(f"module {module_name!r} has no attribute {attr!r}")
    if not callable(target):
        raise UsageError(f"{spec} is not a class or a zero-argument factory")
    try:
        sut = target()
    except Exception as exc:  # the user's constructor failed
        raise UsageError(f"{spec}() failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(sut, SystemUnderTest):
        raise UsageError(
            f"{spec}() returned a {type(sut).__name__}, not a SystemUnderTest: "
            "subclass aire.llm.base.SystemUnderTest and implement invoke()"
        )
    return sut


def _summary(aggregates: dict[str, Any]) -> str:
    failures = aggregates.get("failure_counts") or {}
    failure_text = ", ".join(f"{name} {count}" for name, count in failures.items()) or "none"
    return (
        f"{aggregates.get('n_success', 0)} of {aggregates.get('n_cases', 0)} cases succeeded "
        f"(success_rate {aggregates.get('success_rate', 0.0):.4g}); failures: {failure_text}"
    )


def _run(args: argparse.Namespace) -> int:
    if not args.dataset.is_file():
        raise UsageError(f"dataset not found: {args.dataset}")
    corpus = None
    if args.corpus is not None:
        if not args.corpus.is_dir():
            raise UsageError(f"corpus folder not found: {args.corpus}")
        corpus = {p.stem: p.read_text(encoding="utf-8") for p in sorted(args.corpus.glob("*.md"))}
        if not corpus:
            raise UsageError(f"no .md documents in the corpus folder {args.corpus}")
    named_dir = None
    if args.name is not None:
        if Path(args.name).name != args.name or args.name in ("", ".", ".."):
            raise UsageError(f"--name must be a plain folder name, got {args.name!r}")
        named_dir = args.out / args.name
        if named_dir.exists():
            raise UsageError(f"{named_dir} already exists: choose another --name or remove it")
    cases = load_eval_dataset(args.dataset)  # a malformed set is a ValueError: exit 2
    # The console script does not put the working folder on sys.path. Keep it
    # there while the system is built and run: a factory, or invoke() itself,
    # may import other modules from the user's project.
    cwd = str(Path.cwd())
    added = cwd not in sys.path
    if added:
        sys.path.insert(0, cwd)
    try:
        sut = _load_sut(args.sut)
        runner = ExperimentRunner(sut, RunnerConfig(timeout_s=args.timeout))
        run_dir = runner.run(args.dataset, runs_root=args.out, run_name=args.name, corpus=corpus)
    finally:
        if added:
            sys.path.remove(cwd)
    if named_dir is not None:
        # The runner names the folder after the run id; --name gives it a stable path.
        run_dir = run_dir.rename(named_dir)
    results = EvaluationEngine(corpus=corpus).evaluate_run(load_run_traces(run_dir), cases)
    warning = add_citation_warning(results)
    write_eval_results(run_dir, results)
    print(run_dir)
    print(_summary(results["aggregates"]))
    if warning:
        print(f"aire run: warning: {warning}", file=sys.stderr)
    return EXIT_OK


def _report(args: argparse.Namespace) -> int:
    comparison = compare_runs(args.baseline, args.candidate, ignore=set(args.ignore))
    base = json.loads((args.baseline / "eval_results.json").read_text(encoding="utf-8"))
    cand = json.loads((args.candidate / "eval_results.json").read_text(encoding="utf-8"))
    title = args.title or f"{args.candidate.name} vs {args.baseline.name}"
    render_comparison_report(comparison, base, cand, args.out, title=title)
    print(f"wrote {args.out}")
    return EXIT_OK


def _markdown(args: argparse.Namespace) -> int:
    report = json.loads(args.gate_json.read_text(encoding="utf-8"))
    body = render_gate_markdown(report, title=args.title, details_url=args.details_url)
    atomic_write_text(args.out, body + "\n")
    print(f"wrote {args.out} ({len(body)} characters)")
    return EXIT_OK


def _pr_comment(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("aire pr-comment: GITHUB_TOKEN is not set", file=sys.stderr)
        return EXIT_USAGE
    body = args.body_file.read_text(encoding="utf-8")
    api = GitHubAPI(token, api_url=args.api_url)
    try:
        outcome = upsert_sticky_comment(
            api, args.repo, args.pr, body, expected_head_sha=args.head_sha
        )
    except HeadMismatch as exc:
        # The PR moved on; its newer commit gets its own evaluation and comment.
        print(f"aire pr-comment: not posting a stale result: {exc}")
        return EXIT_OK
    print(f"aire pr-comment: {outcome} the comment on {args.repo}#{args.pr}")
    return EXIT_OK


def _exit_code(text: str) -> int | None:
    """A gate exit code from a workflow output; empty when the step never ran."""
    return int(text) if text.strip().isdigit() else None


def _pr_check(args: argparse.Namespace) -> int:
    report = None
    if args.gate_json.is_file():
        report = json.loads(args.gate_json.read_text(encoding="utf-8"))
    self_exit = _exit_code(args.self_exit)
    outcome = decide(_exit_code(args.base_exit), self_exit, report)
    if not outcome.comparable and isinstance(report, dict):
        # The PR comment shows the self gate, which is the only gate that ran.
        report["self_gate"] = {"exit_code": self_exit}
        atomic_write_text(args.gate_json, json.dumps(report, indent=2) + "\n")
    for line in outcome.annotations:
        print(line)
    print(f"aire pr-check: {'failed' if outcome.exit_code else 'passed'}")
    return outcome.exit_code


def _otel_export(args: argparse.Namespace) -> int:
    traces = load_run_traces(args.run_dir)
    if args.jsonl is not None:
        write_jsonl(traces, args.jsonl, capture_content=args.capture_content)
        print(f"wrote {len(traces)} traces to {args.jsonl}")
        return EXIT_OK
    try:
        from .telemetry.otel_sdk import configure_tracer_provider, emit_traces
    except ImportError:
        print(
            'aire otel-export --endpoint needs the OpenTelemetry SDK: pip install "aire[otel]"',
            file=sys.stderr,
        )
        return EXIT_USAGE
    provider = configure_tracer_provider(
        service_name=args.service_name, otlp_endpoint=args.endpoint
    )
    emit_traces(traces, provider, capture_content=args.capture_content)
    flushed = provider.force_flush()
    provider.shutdown()
    print(f"sent {len(traces)} traces to {args.endpoint} (flushed: {flushed})")
    return EXIT_OK if flushed else EXIT_USAGE


def _otel_ingest(args: argparse.Namespace) -> int:
    traces = spans_to_traces(read_jsonl(args.spans), run_id=args.run_id)
    cases = load_eval_dataset(args.dataset)
    corpus = (
        {p.stem: p.read_text(encoding="utf-8") for p in sorted(args.corpus_dir.glob("*.md"))}
        if args.corpus_dir
        else None
    )
    run_id = args.run_id or (traces[0].run_id if traces else "otel_import")
    store = RunStore(args.out.parent, args.out.name, run_id)
    store.write_manifest(
        created_at=time.time(),
        system_config={"source": "opentelemetry", "spans": args.spans.name},
        dataset_path=args.dataset,
        n_cases=len(cases),
        deterministic=False,
        corpus=corpus,
    )
    for trace in traces:
        store.append_trace(trace)
    results = EvaluationEngine(corpus=corpus).evaluate_run(traces, cases)
    warning = add_citation_warning(results)
    write_eval_results(store.run_dir, results)
    print(f"imported {len(traces)} traces into {store.run_dir} and evaluated them")
    if warning:
        print(f"aire otel-ingest: warning: {warning}", file=sys.stderr)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "gate":
        return run_gate(args.args)
    handlers = {
        "init": _init,
        "run": _run,
        "report": _report,
        "markdown": _markdown,
        "pr-comment": _pr_comment,
        "pr-check": _pr_check,
        "otel-export": _otel_export,
        "otel-ingest": _otel_ingest,
    }
    try:
        return handlers[args.command](args)
    except UsageError as exc:
        print(f"aire {args.command}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, ValueError, KeyError, GitHubError) as exc:  # json errors are ValueErrors
        print(f"aire {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_USAGE


def entry_point() -> None:
    raise SystemExit(main())
