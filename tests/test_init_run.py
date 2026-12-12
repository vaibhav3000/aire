"""aire init and aire run: a starter project, evaluated end to end and gated."""

import json
import sys
from pathlib import Path

import pytest

from aire.cli import main
from aire.scaffold import FILES

RUN = ["run", "--sut", "my_app:MyApp", "--dataset", "eval.jsonl", "--corpus", "corpus"]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh `aire init` project as the working directory, with no cached my_app."""
    assert main(["init", str(tmp_path)]) == 0
    monkeypatch.chdir(tmp_path)
    for name in ("my_app", "not_a_sut", "broken_app", "factory_app"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return tmp_path


def test_init_writes_the_starter_files_and_prints_the_next_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "proj"
    assert main(["init", str(target)]) == 0
    for name, text in FILES.items():
        assert (target / name).read_text(encoding="utf-8") == text
    out = capsys.readouterr().out
    assert "aire run --sut my_app:MyApp --dataset eval.jsonl --corpus corpus --name baseline" in out
    assert "aire gate runs/baseline runs/candidate --ignore latency_ms" in out
    cases = [json.loads(line) for line in FILES["eval.jsonl"].splitlines()]
    assert sum(1 for c in cases if c.get("expect_abstention")) == 1


def test_init_refuses_to_overwrite_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "eval.jsonl").write_text("mine\n", encoding="utf-8")
    assert main(["init", str(tmp_path)]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert (tmp_path / "eval.jsonl").read_text(encoding="utf-8") == "mine\n"
    assert not (tmp_path / "my_app.py").exists()
    assert not (tmp_path / "corpus").exists()


def test_init_force_overwrites(tmp_path: Path) -> None:
    assert main(["init", str(tmp_path)]) == 0
    (tmp_path / "my_app.py").write_text("edited\n", encoding="utf-8")
    assert main(["init", str(tmp_path)]) == 2
    assert (tmp_path / "my_app.py").read_text(encoding="utf-8") == "edited\n"
    assert main(["init", str(tmp_path), "--force"]) == 0
    assert (tmp_path / "my_app.py").read_text(encoding="utf-8") == FILES["my_app.py"]


def test_init_then_run_twice_then_gate(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*RUN, "--name", "baseline"]) == 0
    assert main([*RUN, "--name", "candidate"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""  # no citation warning for the starter app
    first_lines = [line for line in captured.out.splitlines() if line.startswith("runs")]
    assert [Path(line) for line in first_lines] == [Path("runs/baseline"), Path("runs/candidate")]
    assert "3 of 3 cases succeeded" in captured.out

    results = json.loads((project / "runs/baseline/eval_results.json").read_text(encoding="utf-8"))
    assert "warnings" not in results
    assert results["aggregates"]["success_rate"] == 1.0
    assert results["aggregates"]["mean_groundedness"] == 1.0
    manifest = json.loads((project / "runs/baseline/manifest.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "baseline"
    assert manifest["corpus_sha256"]

    assert main(["gate", "runs/baseline", "runs/candidate", "--ignore", "latency_ms"]) == 0
    gate_out = capsys.readouterr().out
    assert "GATE PASSED" in gate_out
    assert "WARNING" not in gate_out


def test_run_without_a_name_prints_the_run_id_folder(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*RUN, "--out", "elsewhere"]) == 0
    run_dir = Path(capsys.readouterr().out.splitlines()[0])
    assert run_dir.parent == Path("elsewhere")
    assert run_dir.name.startswith("run_")
    assert (project / run_dir / "eval_results.json").is_file()


def test_run_accepts_a_factory_that_imports_from_the_working_folder(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Like the console script: the working folder is not on sys.path by itself.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", ".")])
    (project / "factory_app.py").write_text(
        "def make():\n    from my_app import MyApp\n\n    return MyApp()\n", encoding="utf-8"
    )
    run = ["run", "--sut", "factory_app:make", "--dataset", "eval.jsonl", "--corpus", "corpus"]
    assert main([*run, "--name", "factory"]) == 0
    assert "3 of 3 cases succeeded" in capsys.readouterr().out
    assert str(project) not in sys.path  # removed again after the run


def test_run_warns_about_citations_it_cannot_read(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = project / "my_app.py"
    app.write_text(
        app.read_text(encoding="utf-8").replace("[doc:{doc_id}]", "[{doc_id}]"), encoding="utf-8"
    )
    assert main([*RUN, "--name", "bare"]) == 0
    err = capsys.readouterr().err
    assert "aire run: warning: citation format" in err
    assert "[doc:<id>]" in err and "2 answer(s)" in err
    results = json.loads((project / "runs/bare/eval_results.json").read_text(encoding="utf-8"))
    assert len(results["warnings"]) == 1
    assert results["aggregates"]["mean_groundedness"] == 0.0


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--sut", "my_app"], "must look like module:Class"),
        (["--sut", "no_such_module:App"], "cannot import 'no_such_module'"),
        (["--sut", "my_app:Missing"], "has no attribute 'Missing'"),
        (["--sut", "my_app:MIN_SHARED_WORDS"], "not a class or a zero-argument factory"),
        (["--sut", "my_app:words"], "words() failed: TypeError"),
        (["--sut", "not_a_sut:Thing"], "not a SystemUnderTest"),
        (["--sut", "broken_app:App"], "cannot import 'broken_app'"),
        (["--dataset", "missing.jsonl"], "dataset not found"),
        (["--corpus", "no_corpus"], "corpus folder not found"),
        (["--name", "../escape"], "plain folder name"),
    ],
)
def test_run_rejects_bad_input_with_exit_2(
    project: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    (project / "not_a_sut.py").write_text("class Thing:\n    pass\n", encoding="utf-8")
    (project / "broken_app.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    options = {"--sut": "my_app:MyApp", "--dataset": "eval.jsonl", "--corpus": "corpus"}
    options.update(dict(zip(args[::2], args[1::2], strict=True)))
    argv = ["run", *(item for pair in options.items() for item in pair)]
    assert main(argv) == 2
    assert message in capsys.readouterr().err
    assert not (project / "runs").exists()


def test_run_refuses_an_existing_run_folder(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*RUN, "--name", "baseline"]) == 0
    assert main([*RUN, "--name", "baseline"]) == 2
    assert "already exists" in capsys.readouterr().err


def test_run_rejects_a_malformed_dataset(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (project / "eval.jsonl").write_text('{"case_id": "x", "inputs": "typo"}\n', encoding="utf-8")
    assert main(RUN) == 2
    assert "unknown field(s): inputs" in capsys.readouterr().err
