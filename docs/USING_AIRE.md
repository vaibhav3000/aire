# Using aire on your own system

aire evaluates any RAG or agent app that you wrap in a small Python class, on an eval set you write as JSONL, against documents in a folder. You do not need the demo, its corpus or its results. This guide covers the whole path: install, wrap your app, write cases, run, compare two versions in a gate.

The shortest route:

```bash
python -m pip install "git+https://github.com/vaibhav3000/aire.git"
aire init my-eval
cd my-eval
aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus --name baseline
aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus --name candidate
aire gate runs/baseline runs/candidate --ignore latency_ms
```

Then replace the body of `MyApp.invoke` in `my_app.py` with a call to your app, and the cases in `eval.jsonl` with yours.

## 1. Install from git

```bash
python -m pip install "git+https://github.com/vaibhav3000/aire.git"
python -m pip install "aire[otel] @ git+https://github.com/vaibhav3000/aire.git"   # with an extra
```

This project is not on PyPI. The `aire` package on PyPI is a different, unrelated project: `pip install aire` installs the wrong thing. The core has no third-party dependency. The extras (one per provider SDK, `otel`, and `all`) are listed under `[project.optional-dependencies]` in [`pyproject.toml`](../pyproject.toml); you only need one to use aire's own provider adapters or the OTLP/HTTP exporter, never to evaluate your own app.

## 2. Wrap your app in a SystemUnderTest

`aire init` writes a working example to `my_app.py`. The contract is one class with one method:

```python
from typing import Any

from aire.llm.base import SUTResult, SystemUnderTest


class MyApp(SystemUnderTest):
    name = "my_app"  # names the spans and the default run name
    deterministic = False  # an LLM app: replays are not bit identical

    def __init__(self) -> None:
        # Recorded in the run's manifest.json and in every trace, so two runs
        # can be told apart. Put the model, prompt version, top_k, and so on.
        self.config = {"model": "my-model", "top_k": 3}

    def invoke(self, case_input: str, case_context: dict[str, Any] | None = None) -> SUTResult:
        docs = my_retriever.search(case_input, k=3)
        answer = my_generator.answer(case_input, docs)  # cites [doc:<id>]
        return SUTResult(
            answer=answer,
            retrieved_doc_ids=[doc.id for doc in docs],
            prompt_text=case_input,
        )
```

`aire run --sut module:Class` imports the module from the current directory and calls `Class()` with no arguments; a zero-argument factory function works too. The class must subclass `SystemUnderTest`.

How the runner calls it:

- `invoke(case_input)` once per case, one case at a time, with the case's `input` string. `case_context` is always `None` from `aire run`.
- Each call runs in a worker thread with a timeout (`aire run --timeout S`, default 30 seconds). An exception or a timeout is recorded as the case's error and scored as an `invocation_error`; the run carries on.
- `before_invoke()` runs before each call, outside the timer. Put client-side pacing there (waiting for a rate-limit slot) so it does not count as latency. The default does nothing.
- `deterministic` is stored in the manifest. Set it to `False` for anything that calls an LLM.

What `invoke` returns, `SUTResult`:

| Field | Type | Use |
| --- | --- | --- |
| `answer` | `str` or `None` | The final answer. `None` or empty is a failed invocation. |
| `retrieved_doc_ids` | `list[str]` | The ids of the documents you retrieved, best first. Retrieval metrics read it, and groundedness only accepts citations of documents listed here. |
| `tool_calls` | `list[dict]` | For agents: `{"name": str, "args": dict, "valid": bool}` per call. |
| `prompt_text` | `str` | The prompt you sent; only used to estimate tokens when `usage` is missing. |
| `usage` | `dict` or `None` | Real token counts: `prompt_tokens`, `completion_tokens`, optional `token_source` (default `"api"`), `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`. Without it, tokens are estimated at about four characters per token and labelled `"heuristic"`. |
| `error` | `str` or `None` | Report a failure you caught yourself (a provider error); the case is scored as an `invocation_error`. |
| `wait_ms` | `float` | Time spent deliberately waiting inside `invoke` (retry backoff). It is subtracted from the measured latency and recorded on the span. |
| `span_attributes` | `dict` | Extra attributes for the case's span, for example the number of provider attempts. |
| `spans` | `list[Span]` | Optional finer steps (retrieval, each model attempt) hung under the case's span. |

## 3. Write the eval set (JSONL)

One JSON object per line. Blank lines and lines starting with `#` are skipped. The loader is strict: an unknown field (a typo such as `expect_abstension`), a flag that is not a JSON boolean, or a duplicate `case_id` stops the run with the line number.

```json
{"case_id": "refund_window", "input": "How many days do I have to request a refund?", "expected_keywords": ["30 days"], "supporting_doc_ids": ["refunds"]}
{"case_id": "gift_cards", "input": "Can I pay with a gift card?", "expect_abstention": true, "must_cite": false}
```

Every field of `EvalCase`, its default, and what it turns on. The engine only scores what a case specifies.

| Field | Type, default | Metrics it turns on |
| --- | --- | --- |
| `case_id` | string, required | Unique id; the gate pairs cases across runs by it. |
| `input` | string, required | Passed to `invoke`. |
| `expected_keywords` | list of strings, `[]` | `keyword_recall`: the share of keywords found in the answer, ignoring case, on word boundaries. Below 0.5 the case fails as `incomplete_answer`. |
| `expected_answer` | string or null, `null` | `exact_match` after lowercasing and collapsing whitespace (`answer_mismatch`). |
| `supporting_doc_ids` | list of strings, `[]` | `retrieval_recall_at_1`, `retrieval_recall_at_3` and `retrieval_mrr_at_3` against `retrieved_doc_ids`; with `must_cite`, also `gold_citation_recall`. A gold document missing from the top 3 fails the case as `retrieval_miss`. |
| `must_cite` | boolean, **`true`** | For cases without `expect_abstention`: `gold_citation_recall`, `citation_precision`, and with a corpus `groundedness`. Uncited claims count as unsupported; below 0.5 groundedness the case fails as `ungrounded`. Set it to `false` for cases whose answers need no citation (most agent tasks). |
| `expect_abstention` | boolean, `false` | The question is unanswerable: `abstention_correct` is 1 only when the answer is exactly "I don't know." or "I do not know." (case, curly apostrophes, trailing punctuation and citations are ignored; other refusal wordings count as answers). No citation metrics. |
| `expected_tool` | string or null, `null` | `tool_selection_correct`: the tool was called. |
| `expected_tool_args` | object, `{}` | With `expected_tool`: `tool_args_match`, the share of these key/value pairs in the first call's `args`. |
| `expected_tool_sequence` | list of strings, `[]` | Agent trajectories: `tool_selection_accuracy`, `tool_call_precision`, `step_efficiency`, `n_steps`. |
| `tags` | list of strings, `[]` | Not scored; for your own grouping. |

Every case also gets `errors`, `abstention_accuracy`, `false_refusal` (answerable cases that abstained), `latency_ms`, `total_tokens`, `cost_usd`, and a `failure` category; `success_rate` is the share of cases with no failure. The failure taxonomy and every metric are described in the [README](../README.md) and [GLOSSARY.md](GLOSSARY.md).

Note the default `must_cite: true`: a case that you do not expect to cite still has its citations scored unless you set it to `false`.

## 4. The corpus folder

`aire run --corpus DIR` reads every `*.md` file directly inside `DIR` (not subfolders). A document's id is its file name without `.md`: `corpus/refunds.md` is `refunds`. These are the ids your app cites and returns in `retrieved_doc_ids`, and the ids your cases list in `supporting_doc_ids`.

The corpus is used for `groundedness`: a claim is supported when at least half of its content words occur in a document that the claim cites and that the app retrieved. It is a lexical check, not entailment. Without `--corpus` there is no groundedness metric. The corpus hash is stored in `manifest.json`, and the gate warns when two runs used different corpora.

If your documents live elsewhere (a vector store, a database), export the text that your app can retrieve to one `.md` file per id.

## 5. The citation format: `[doc:<id>]`

aire recognises exactly one citation form:

| Answer text | Cites |
| --- | --- |
| `Refunds take 30 days [doc:refunds].` | `refunds` |
| `[doc:refunds, billing]` or `[doc:refunds; billing]` | `refunds` and `billing` |
| `[doc:refunds; doc:billing]` or `[doc:refunds][doc:billing]` | `refunds` and `billing` |
| `[DOC: refunds]` | `refunds` (the prefix ignores case, spaces may follow the colon) |

An id is letters, digits, `_`, `.` and `-`. Each sentence and each line of the answer is a separate claim, and a citation belongs to the claim it follows, so cite every sentence.

Not recognised: `[refunds]`, `(doc:refunds)`, `[1]`, footnotes, URLs, `[doc:my file]` (a space in the id). An answer that cites this way scores zero on `gold_citation_recall` and `groundedness`. If your app has its own format, rewrite it to `[doc:<id>]` inside `invoke` before returning.

When a run has cases that must cite and produced an answer, but none of those answers contains a recognisable citation, aire warns:

- `aire run` prints the warning on stderr and stores it under `warnings` in `eval_results.json` (the key is absent when there is nothing to warn about);
- `aire gate` prints a `WARNING:` line above its verdict and adds the warning to its `--report` JSON (`warnings` and `citation_warnings`), and the PR comment from `aire markdown` shows it near the top.

The warning does not change the gate's exit code. It is there because a baseline that already cites in the wrong form scores zero, so a candidate that stops citing altogether also scores zero and the gate sees no change.

## 6. Run, gate, report

```bash
aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus --name baseline
# change the app, the prompt or the model
aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus --name candidate
aire gate runs/baseline runs/candidate --ignore latency_ms --report gate.json
aire report runs/baseline runs/candidate --out report.html
aire markdown gate.json --out comment.md --title "my change"
```

`aire run` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--sut module:Class` | required | The class or zero-argument factory, imported from the current directory. |
| `--dataset FILE` | required | The JSONL eval set. |
| `--corpus DIR` | none | The `*.md` documents, for groundedness. |
| `--out DIR` | `runs` | Where run folders go. |
| `--name NAME` | the run id | The run folder becomes `OUT/NAME`; it must not exist yet. |
| `--timeout S` | 30 | Seconds per case. |

It prints the run folder on the first line, then a summary such as `3 of 3 cases succeeded (success_rate 1); failures: none`. A run folder holds `manifest.json` (system config, dataset and corpus hashes), `traces.jsonl` (one trace per case) and `eval_results.json` (per-case scores, aggregates with 95% intervals, failure counts). Exit code 2 means bad input: a malformed `--sut`, a module that does not import, a class that is not a `SystemUnderTest`, a missing dataset or corpus, or an invalid eval set.

`aire gate BASE CAND` compares two evaluated runs of the same eval set (it checks the dataset hash and the case ids). It exits 0 when no gated metric regressed, 1 on a regression and 2 on unusable input. Scores in [0, 1] regress when they drop by more than 0.02 (`--threshold`, `--override metric=value`); latency, tokens and cost use a relative tolerance. With at least 10 paired cases a change must also be significant in a paired test; with fewer, the tolerance alone decides. Latency is noisy on small or fast runs, so `--ignore latency_ms` is a sensible default. `aire report` renders the same comparison as an HTML page with per-case attribution, and `aire markdown` turns the gate's `--report` JSON into a PR comment.

## 7. No code: `aire otel-ingest`

If your app already emits OpenTelemetry GenAI spans, you can skip the `SystemUnderTest` entirely. Export one trace per eval case as OTLP JSON lines (the shape a collector's file exporter writes), then:

```bash
aire otel-ingest spans.jsonl --dataset eval.jsonl --corpus-dir corpus --out runs/from_otel
aire gate runs/baseline runs/from_otel --ignore latency_ms
```

Each trace's root span supplies the case: `aire.case_id` (else `gen_ai.conversation.id`) must equal a `case_id` in the eval set, the answer is the text of `gen_ai.output.messages`, `aire.retrieved_doc_ids` gives the retrieved ids, and `execute_tool` spans become tool calls. A trace for an unknown case id is an error; a case without a trace is scored as a failed invocation. The same `[doc:<id>]` rule and citation warning apply. See [trace_schema.md](trace_schema.md) for the full mapping.

## 8. From Python

`aire run` is a thin wrapper; the same steps from code:

```python
from pathlib import Path

from aire.evaluator.engine import EvaluationEngine, add_citation_warning, write_eval_results
from aire.runner import ExperimentRunner, RunnerConfig, load_eval_dataset
from aire.tracing.storage import load_run_traces

from my_app import MyApp

corpus = {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path("corpus").glob("*.md"))}
run_dir = ExperimentRunner(MyApp(), RunnerConfig(timeout_s=30)).run(
    "eval.jsonl", runs_root="runs", corpus=corpus
)
results = EvaluationEngine(corpus=corpus).evaluate_run(
    load_run_traces(run_dir), load_eval_dataset("eval.jsonl")
)
add_citation_warning(results)  # only adds "warnings" when it applies
write_eval_results(run_dir, results)
```

For an async app with many concurrent calls, `aire.runner.async_runner` has `AsyncSystemUnderTest` (implement `ainvoke`) and `AsyncExperimentRunner`, which bounds concurrency and cancels a call that times out. `aire run` drives the sync `SystemUnderTest` only.
