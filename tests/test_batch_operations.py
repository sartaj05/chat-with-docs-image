import io
import zipfile

from langchain_core.documents import Document

import app


def test_export_selected_files_bytes_contains_only_requested_files(monkeypatch):
    monkeypatch.setattr(
        app,
        "load_documents_json",
        lambda _: [
            Document(page_content="alpha body", metadata={"file_name": "alpha.txt"}),
            Document(page_content="beta body", metadata={"file_name": "beta.txt"}),
        ],
    )

    payload, file_name = app.export_selected_files_bytes("Research Docs", ["beta.txt"])

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert file_name == "research_docs_selected_files.zip"
        assert archive.namelist() == ["beta.txt.txt"]
        assert archive.read("beta.txt.txt") == b"beta body"
