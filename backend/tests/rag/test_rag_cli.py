"""``python -m src.rag ingest <file> --scope global|<model_id>``: a thin wrapper over the ingest."""

from src.rag import __main__ as cli
from src.rag import service
from src.rag.core.ingest import IngestResult


def test_ingest_passes_the_file_and_the_model_scope_to_the_service(monkeypatch, tmp_path, capsys):
    doc = tmp_path / "notes.md"
    doc.write_text("Some notes.", encoding="utf-8")
    calls = []

    def fake_ingest(path, scope):
        calls.append((path, scope))
        return IngestResult(document_id="abc", chunks=2)

    monkeypatch.setattr(service, "ingest_file", fake_ingest)

    code = cli.main(["ingest", str(doc), "--scope", "model-a"])

    assert code == 0
    [(path, scope)] = calls
    assert path == doc
    assert scope.storage_label == "model-a"
    assert "2 chunks" in capsys.readouterr().out


def test_the_global_keyword_stores_a_global_document(monkeypatch, tmp_path):
    doc = tmp_path / "shap.txt"
    doc.write_text("SHAP.", encoding="utf-8")
    scopes = []
    monkeypatch.setattr(
        service,
        "ingest_file",
        lambda path, scope: scopes.append(scope) or IngestResult(document_id="x", chunks=1),
    )

    assert cli.main(["ingest", str(doc), "--scope", "global"]) == 0
    assert scopes[0].storage_label == "global"


def test_a_refused_file_is_reported_on_stderr_with_exit_code_one(monkeypatch, tmp_path, capsys):
    doc = tmp_path / "paper.pdf"
    doc.write_bytes(b"%PDF-1.4")

    def refuse(path, scope):
        raise ValueError("Unsupported file type for 'paper.pdf': use a .md or .txt file.")

    monkeypatch.setattr(service, "ingest_file", refuse)

    assert cli.main(["ingest", str(doc), "--scope", "global"]) == 1
    assert "Unsupported file type" in capsys.readouterr().err


def test_a_missing_store_is_reported_on_stderr_with_exit_code_one(monkeypatch, tmp_path, capsys):
    doc = tmp_path / "notes.md"
    doc.write_text("Notes.", encoding="utf-8")

    def unavailable(path, scope):
        raise service.RagUnavailable("RAG_DATABASE_URL is not set.")

    monkeypatch.setattr(service, "ingest_file", unavailable)

    assert cli.main(["ingest", str(doc), "--scope", "global"]) == 1
    assert "RAG_DATABASE_URL" in capsys.readouterr().err
