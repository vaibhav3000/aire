"""The starter project that `aire init` writes.

The files are Python string constants rather than package data, so they ship
in every install. The starter system retrieves from corpus/, answers by
quoting the best matching sentence and cites it as [doc:<id>], and the eval
set covers two answerable questions and one it must abstain on. With the
files as written, `aire run` scores every case a success.
"""

from __future__ import annotations

from pathlib import Path

MY_APP = '''"""A starter system under test for aire.

Replace the body of invoke() with a call to your own RAG or agent app, and
keep the contract the metrics rely on:

- cite every claim as [doc:<id>], where <id> is a file name in corpus/
  without ".md" (several documents: [doc:refunds, shipping]);
- return the ids of the documents you retrieved in retrieved_doc_ids;
- answer exactly "I don't know." when the documents do not cover the question.

Run it with:  aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from aire.llm.base import SUTResult, SystemUnderTest

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
WORD_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\\s+|\\n+")
STOPWORDS = {"a", "an", "and", "can", "do", "how", "i", "is", "of", "the", "to", "with"}
# A document must share at least this many words with the question.
MIN_SHARED_WORDS = 2


def words(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS}


class MyApp(SystemUnderTest):
    name = "my_app"
    # An LLM app sets this to False: its replays are not bit identical.
    deterministic = True

    def __init__(self) -> None:
        # Document ids are corpus file names without ".md", as in aire run --corpus.
        self.docs = {
            path.stem: path.read_text(encoding="utf-8")
            for path in sorted(CORPUS_DIR.glob("*.md"))
        }
        self.config = {"retriever": "word overlap", "min_shared": MIN_SHARED_WORDS}

    def invoke(
        self, case_input: str, case_context: dict[str, Any] | None = None
    ) -> SUTResult:
        # Retrieve: the document sharing the most words with the question.
        question = words(case_input)
        shared = {doc_id: len(question & words(d)) for doc_id, d in self.docs.items()}
        doc_id = max(shared, key=shared.__getitem__, default=None)
        if doc_id is None or shared[doc_id] < MIN_SHARED_WORDS:
            return SUTResult(answer="I don't know.", prompt_text=case_input)
        # Generate: quote its best sentence and cite the document.
        text = "\\n".join(
            line for line in self.docs[doc_id].splitlines() if not line.startswith("#")
        )
        sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
        best = max(sentences, key=lambda s: len(question & words(s)))
        return SUTResult(
            answer=f"{best} [doc:{doc_id}]",
            retrieved_doc_ids=[doc_id],
            prompt_text=case_input,
        )
'''

EVAL_JSONL = (
    '{"case_id": "refund_window", "input": "How many days do I have to request a refund?", '
    '"expected_keywords": ["30 days"], "supporting_doc_ids": ["refunds"], '
    '"tags": ["answerable"]}\n'
    '{"case_id": "express_shipping", "input": "How fast is express shipping?", '
    '"expected_keywords": ["next business day"], "supporting_doc_ids": ["shipping"], '
    '"tags": ["answerable"]}\n'
    '{"case_id": "gift_cards", "input": "Can I pay with a gift card?", '
    '"expect_abstention": true, "must_cite": false, "tags": ["unanswerable"]}\n'
)

REFUNDS_MD = """# Refunds

Customers can request a full refund within 30 days of purchase.
Refunds are paid back to the original payment method within five business days.
"""

SHIPPING_MD = """# Shipping

Standard shipping takes three to five business days within the country.
Express shipping delivers on the next business day for orders placed before noon.
"""

FILES: dict[str, str] = {
    "my_app.py": MY_APP,
    "eval.jsonl": EVAL_JSONL,
    "corpus/refunds.md": REFUNDS_MD,
    "corpus/shipping.md": SHIPPING_MD,
}


class ScaffoldExistsError(FileExistsError):
    """Some starter files already exist and --force was not given."""

    def __init__(self, existing: list[Path]) -> None:
        self.existing = existing
        names = ", ".join(str(p) for p in existing)
        super().__init__(f"refusing to overwrite existing file(s): {names} (use --force)")


def write_scaffold(directory: str | Path, *, force: bool = False) -> list[Path]:
    """Write the starter files into `directory` and return their paths.

    Nothing is written when any of them already exists, unless `force`.
    """
    root = Path(directory)
    targets = [root / name for name in FILES]
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        raise ScaffoldExistsError(existing)
    for path, text in zip(targets, FILES.values(), strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return targets
