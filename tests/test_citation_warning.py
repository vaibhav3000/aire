"""The citation format warning: answers that must cite but carry no [doc:<id>] citation.

A system that cites as "[refunds]" scores zero on groundedness and gold
citation recall in every version, so without a warning the gate would pass a
version that stops citing altogether.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from aire.evaluator.engine import (
    EvaluationEngine,
    add_citation_warning,
    count_uncited_answers,
    write_eval_results,
)
from aire.llm.base import SUTResult, SystemUnderTest
from aire.regression.gate import EXIT_PASS, run_gate
from aire.report.markdown import render_gate_markdown
from aire.runner.dataset import EvalCase
from aire.runner.runner import ExperimentRunner
from aire.schema import Trace
from aire.tracing.storage import load_run_traces

ROOT = Path(__file__).resolve().parents[1]
CORPUS = {
    "refunds": "Refunds are issued within 30 days of the charge to the original card.",
    "billing": "Invoices are sent on the first day of each month by email.",
}
CASES = [
    EvalCase(
        case_id="refund_window",
        input="When are refunds issued?",
        expected_keywords=["30 days"],
        supporting_doc_ids=["refunds"],
    ),
    EvalCase(
        case_id="invoice_day",
        input="When are invoices sent?",
        expected_keywords=["first day"],
        supporting_doc_ids=["billing"],
    ),
    EvalCase(case_id="mars", input="Do you ship to Mars?", expect_abstention=True, must_cite=False),
]
ANSWERS = {
    "When are refunds issued?": (
        "Refunds are issued within 30 days of the charge to the original card.",
        "refunds",
    ),
    "When are invoices sent?": (
        "Invoices are sent on the first day of each month by email.",
        "billing",
    ),
}
DATASET_LINES = [
    {
        "case_id": c.case_id,
        "input": c.input,
        "expected_keywords": c.expected_keywords,
        "supporting_doc_ids": c.supporting_doc_ids,
        **({"expect_abstention": True, "must_cite": False} if c.expect_abstention else {}),
    }
    for c in CASES
]


def _cite(style: str, doc_id: str) -> str:
    return {"doc": f" [doc:{doc_id}]", "bare": f" [{doc_id}]", "none": ""}[style]


def _evaluate(style: str) -> dict[str, Any]:
    traces = []
    for case in CASES:
        if case.expect_abstention:
            answer, retrieved = "I don't know.", []
        else:
            sentence, doc_id = ANSWERS[case.input]
            answer, retrieved = sentence + _cite(style, doc_id), [doc_id]
        traces.append(
            Trace(
                run_id="r",
                case_id=case.case_id,
                system_config={},
                final_answer=answer,
                retrieved_doc_ids=retrieved,
            )
        )
    return EvaluationEngine(corpus=CORPUS).evaluate_run(traces, CASES)


def test_bare_bracket_citations_trigger_the_warning() -> None:
    results = _evaluate("bare")
    assert results["aggregates"]["mean_groundedness"] == 0.0
    assert count_uncited_answers(results["per_case"]) == 2  # the abstention case is not counted
    warning = add_citation_warning(results)
    assert warning is not None
    assert results["warnings"] == [warning]
    assert "[doc:<id>]" in warning
    assert "2 answer(s)" in warning


def test_doc_citations_do_not_trigger_the_warning() -> None:
    results = _evaluate("doc")
    assert results["aggregates"]["mean_groundedness"] == 1.0
    before = json.dumps(results, sort_keys=True)
    assert count_uncited_answers(results["per_case"]) == 0
    assert add_citation_warning(results) is None
    assert json.dumps(results, sort_keys=True) == before
    assert "warnings" not in results


@pytest.mark.parametrize(
    "answer",
    ["Yes, see [doc:refunds, billing].", "Yes [doc:refunds; doc:billing].", "Yes [DOC: refunds]."],
)
def test_one_recognised_citation_anywhere_is_enough(answer: str) -> None:
    rows = [
        {"case_id": "a", "gold_citation_recall": 0.0, "errors": 0, "answer": "No citation."},
        {"case_id": "b", "gold_citation_recall": 1.0, "errors": 0, "answer": answer},
    ]
    assert count_uncited_answers(rows) == 0


def test_failed_calls_abstentions_and_cases_that_need_no_citation_are_skipped() -> None:
    rows = [
        {"case_id": "failed", "gold_citation_recall": 0.0, "errors": 1, "answer": None},
        {
            "case_id": "abstained",
            "gold_citation_recall": 0.0,
            "errors": 0,
            "answer": "I don't know.",
        },
        {"case_id": "no_cite", "errors": 0, "answer": "An answer that needs no citation."},
    ]
    assert count_uncited_answers(rows) == 0
    rows.append(
        {"case_id": "uncited", "gold_citation_recall": 0.0, "errors": 0, "answer": "Uncited."}
    )
    assert count_uncited_answers(rows) == 1


def test_evaluate_run_never_adds_warnings() -> None:
    assert "warnings" not in _evaluate("bare")


@pytest.mark.parametrize("run", ["v1_baseline", "v2_improved", "agent_baseline"])
def test_committed_demo_style_results_get_no_warning(run: str) -> None:
    results = json.loads((ROOT / "results" / run / "eval_results.json").read_text(encoding="utf-8"))
    assert "warnings" not in results
    assert add_citation_warning(results) is None
    assert "warnings" not in results


class _Cites(SystemUnderTest):
    """Answers every case the same way, citing in the given style."""

    def __init__(self, style: str) -> None:
        self.name = f"cites_{style}"
        self.config = {"style": style}
        self.style = style

    def invoke(self, case_input: str, case_context: dict[str, Any] | None = None) -> SUTResult:
        if case_input not in ANSWERS:
            return SUTResult(answer="I don't know.")
        sentence, doc_id = ANSWERS[case_input]
        return SUTResult(answer=sentence + _cite(self.style, doc_id), retrieved_doc_ids=[doc_id])


def _run(tmp_path: Path, style: str) -> Path:
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text("".join(json.dumps(d) + "\n" for d in DATASET_LINES), encoding="utf-8")
    run_dir = ExperimentRunner(_Cites(style)).run(dataset, tmp_path / "runs", corpus=CORPUS)
    results = EvaluationEngine(corpus=CORPUS).evaluate_run(load_run_traces(run_dir), CASES)
    write_eval_results(run_dir, results)
    return run_dir


def test_the_gate_warns_when_both_versions_cite_in_another_form(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _run(tmp_path, "bare")
    cand = _run(tmp_path, "none")  # the citation-stripping regression
    report_path = tmp_path / "gate.json"
    code = run_gate([str(base), str(cand), "--ignore", "latency_ms", "--report", str(report_path)])
    out = capsys.readouterr().out

    # Exit code semantics are unchanged: every citation metric is 0 in both runs.
    assert code == EXIT_PASS
    lines = out.splitlines()
    warnings = [line for line in lines if line.startswith("WARNING: citation format:")]
    assert len(warnings) == 2
    assert "in the baseline run" in warnings[0] and "in the candidate run" in warnings[1]
    assert all("[doc:<id>]" in w and "2 answer(s)" in w for w in warnings)
    assert lines.index(warnings[-1]) < next(
        i for i, line in enumerate(lines) if line.startswith("GATE")
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [(c["run"], c["n_cases"]) for c in report["citation_warnings"]] == [
        ("baseline", 2),
        ("candidate", 2),
    ]
    assert all(c["message"] in report["warnings"] for c in report["citation_warnings"])

    markdown = render_gate_markdown(report, title="stripped citations")
    assert markdown.count("`[doc:<id>]`") == 2
    assert "no recognisable citation in the candidate run" in markdown
    assert "_doc:_id__" not in markdown  # not mangled through the generic notes


def test_the_gate_report_has_no_citation_warning_when_answers_cite(tmp_path: Path) -> None:
    base = _run(tmp_path, "doc")
    cand = _run(tmp_path, "doc")
    report_path = tmp_path / "gate.json"
    assert (
        run_gate([str(base), str(cand), "--ignore", "latency_ms", "--report", str(report_path)])
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "citation_warnings" not in report
    assert not any("citation format" in w for w in report["warnings"])


def test_markdown_ignores_malformed_citation_entries() -> None:
    report = json.loads(
        (ROOT / "results" / "v2_improved_vs_v1_baseline.json").read_text(encoding="utf-8")
    )
    report["citation_warnings"] = [
        {"run": "<script>", "n_cases": 3},
        {"run": "candidate", "n_cases": "3"},
        {"run": "candidate", "n_cases": True},
        "not an object",
    ]
    report["warnings"] = [*report.get("warnings", []), ["unhashable"]]
    markdown = render_gate_markdown(report, title="t")
    assert "no recognisable citation" not in markdown
    assert "<script>" not in markdown
