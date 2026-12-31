"""RQ tasks for asynchronous document ingestion."""

from __future__ import annotations

import io
import os
from typing import Any, Dict, List

from chat_with_docs.durable_storage import DurableStorage, DurableStorageError
from chat_with_docs.job_queue import update_job_progress
from chat_with_docs.observability import observe_operation, set_observability_context
from chat_with_docs.pii_redaction import redact_text, scan_pii


class StoredUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str, content_type: str = "") -> None:
        super().__init__(data)
        self.name = name
        self.type = content_type or "application/octet-stream"
        self.size = len(data)


def queue_health_probe(should_fail: bool = False) -> Dict[str, Any]:
    """Small RQ probe used by staging to verify success and failure handling."""
    if should_fail:
        raise RuntimeError("Intentional queue health probe failure")
    return {"status": "ok", "probe": "queue"}


def _get_embedder(app_module, provider: str, embedding_model: str):
    if provider == app_module.AI_OLLAMA:
        if app_module.OllamaEmbeddings is None:
            raise RuntimeError("Ollama support is not installed in the worker environment.")
        return app_module.OllamaEmbeddings(model=embedding_model)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is required for Gemini background indexing.")
    return app_module.GeminiEmbeddings(model="gemini-embedding-001", api_key=api_key)


def _report_progress(
    storage: DurableStorage,
    workspace_id: str,
    collection_name: str,
    status: str,
    progress: int,
    message: str = "",
    error: str = "",
) -> None:
    update_job_progress(status, progress, message)
    try:
        from rq import get_current_job
        job = get_current_job()
        if job is not None:
            storage.save_processing_job(
                job.id,
                workspace_id,
                collection_name,
                status,
                progress=progress,
                message=message,
                error=error,
            )
    except Exception:
        # A database status update must not turn a completed job into a failure.
        pass
    if status in {"completed", "failed", "cancelled"}:
        try:
            from chat_with_docs.job_webhooks import emit_job_webhook
            from rq import get_current_job
            current_job = get_current_job()
            emit_job_webhook(
                f"document_job.{status}",
                {
                    "job_id": current_job.id if current_job is not None else "",
                    "workspace_id": workspace_id,
                    "collection_name": collection_name,
                    "status": status,
                    "progress": progress,
                    "message": message,
                    "error": error[:2000] if error else "",
                },
            )
        except Exception:
            # Webhook delivery must never change the processing outcome.
            pass


def _process_document_job(payload: Dict[str, Any], storage: DurableStorage) -> Dict[str, Any]:
    """Extract, embed, and persist one queued upload batch."""
    import app

    workspace_id = payload["workspace_id"]
    collection_name = payload["collection_name"]
    set_observability_context(workspace_id=workspace_id)
    provider = payload.get("ai_provider", app.AI_GEMINI)
    embedding_model = payload.get("ollama_embedding_model", app.DEFAULT_OLLAMA_EMBEDDING_MODEL)
    layout_aware = bool(payload.get("layout_aware_ocr", False))
    descriptors = payload.get("files", [])

    if not storage.r2_enabled:
        raise DurableStorageError("R2 must be configured before queued uploads can run.")
    if not storage.postgres_read_enabled:
        raise DurableStorageError(
            "Queued indexing requires DURABLE_STORAGE_MODE=postgres and a configured DATABASE_URL."
        )

    _report_progress(storage, workspace_id, collection_name, "processing", 5, "Loading queued files...")
    uploads: List[StoredUpload] = []
    for descriptor in descriptors:
        data = storage.get_bytes(descriptor["object_key"])
        uploads.append(StoredUpload(data, descriptor["name"], descriptor.get("content_type", "")))

    deadline = app.start_processing_deadline()
    pdf_files = [file for file in uploads if file.name.lower().endswith(".pdf")]
    image_files = [file for file in uploads if file.name.lower().endswith((".jpg", ".jpeg", ".png"))]
    docx_files = [file for file in uploads if file.name.lower().endswith(".docx")]
    txt_files = [file for file in uploads if file.name.lower().endswith(".txt")]
    csv_files = [file for file in uploads if file.name.lower().endswith(".csv")]
    xlsx_files = [file for file in uploads if file.name.lower().endswith(".xlsx")]
    pptx_files = [file for file in uploads if file.name.lower().endswith(".pptx")]

    _report_progress(storage, workspace_id, collection_name, "processing", 20, "Extracting text and OCR...")
    documents = []
    documents.extend(app.extract_documents_from_pdfs(pdf_files, deadline=deadline, layout_aware=layout_aware))
    documents.extend(app.extract_documents_from_images(image_files, deadline=deadline, layout_aware=layout_aware))
    documents.extend(app.extract_documents_from_docx(docx_files, deadline=deadline))
    documents.extend(app.extract_documents_from_txt(txt_files, deadline=deadline))
    documents.extend(app.extract_documents_from_csv(csv_files, deadline=deadline))
    documents.extend(app.extract_documents_from_xlsx(xlsx_files, deadline=deadline))
    documents.extend(app.extract_documents_from_pptx(pptx_files, deadline=deadline))

    if not documents:
        raise RuntimeError("No extractable text was found in the queued files.")

    pii_mode = os.getenv("PII_MODE", "off").strip().lower()
    if pii_mode in {"scan", "redact"}:
        for document in documents:
            if pii_mode == "redact":
                document.page_content, counts = redact_text(document.page_content)
                document.metadata["pii_redacted"] = bool(counts)
            else:
                counts = scan_pii(document.page_content)
            if counts:
                document.metadata["pii_types"] = sorted(counts)
                document.metadata["pii_counts"] = counts

    object_keys = {descriptor["name"]: descriptor["object_key"] for descriptor in descriptors}
    for document in documents:
        key = object_keys.get(document.metadata.get("file_name"))
        if key:
            document.metadata["source_object_key"] = key

    existing_rows = storage.load_documents(workspace_id, collection_name)
    existing_documents = app.deserialize_documents(existing_rows)
    incoming_names = {document.metadata.get("file_name") for document in documents}
    documents = [
        document for document in existing_documents
        if document.metadata.get("file_name") not in incoming_names
    ] + documents

    _report_progress(storage, workspace_id, collection_name, "processing", 65, "Creating embeddings...")
    embedder = _get_embedder(app, provider, embedding_model)
    vectors = embedder.embed_documents([document.page_content for document in documents])
    app.check_processing_deadline(deadline)
    storage.save_documents(
        workspace_id,
        collection_name,
        app.serialize_documents(documents),
        embeddings=vectors,
    )
    _report_progress(
        storage,
        workspace_id,
        collection_name,
        "completed",
        100,
        f"Indexed {len(documents)} chunks.",
    )
    return {"documents": len(documents), "collection": collection_name}


def process_document_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """RQ entrypoint that records terminal failures before re-raising them."""
    storage = DurableStorage()
    try:
        with observe_operation(
            "document_processing",
            workspace_id=payload.get("workspace_id", ""),
            collection_name=payload.get("collection_name", ""),
        ):
            return _process_document_job(payload, storage)
    except Exception as error:
        _report_progress(
            storage,
            payload.get("workspace_id", ""),
            payload.get("collection_name", ""),
            "failed",
            100,
            "Background processing failed.",
            error=str(error)[:2000],
        )
        raise
