"""Curated sample content for a safe, repeatable product demo."""

from __future__ import annotations

from typing import Dict, List


DEMO_COLLECTION = "demo_workspace"


def sample_documents() -> List[Dict[str, str]]:
    return [
        {
            "file_name": "project-overview.md",
            "file_type": "Markdown",
            "category": "Research",
            "tags": "demo, product, overview",
            "text": (
                "# Chat With Docs Image\n\n"
                "Chat With Docs Image is a document intelligence workspace for uploading, "
                "searching, comparing, and discussing PDF, image, DOCX, Markdown, and text files. "
                "It combines OCR, hybrid retrieval, source citations, summaries, and isolated "
                "workspaces so users can inspect the evidence behind each answer.\n\n"
                "The application supports Gemini Cloud and Ollama Offline modes. Local mode keeps "
                "documents and indexes on disk, while production mode can use PostgreSQL, object "
                "storage, Redis, and background workers."
            ),
        },
        {
            "file_name": "security-and-workspaces.txt",
            "file_type": "TXT",
            "category": "Legal",
            "tags": "demo, security, workspace",
            "text": (
                "Workspace security notes\n\n"
                "Each local account receives an isolated workspace directory. Authentication uses "
                "PBKDF2 password hashes, lockout protection, session expiry, and audit events. "
                "Production deployments should use OIDC, PostgreSQL persistence, encrypted object "
                "storage, and a secret manager.\n\n"
                "Document answers should display source file names and chunk citations. A reviewer "
                "can compare versions, restore a previous version, export the audit log, and revoke "
                "an expiring share link."
            ),
        },
        {
            "file_name": "release-notes.md",
            "file_type": "Markdown",
            "category": "Work",
            "tags": "demo, release, features",
            "text": (
                "# Demo release notes\n\n"
                "This sample workspace demonstrates multi-collection hybrid search, OCR confidence "
                "review, configurable summary templates, document chat, export formats, connector "
                "sync schedules, notification preferences, and mobile-friendly light/dark themes.\n\n"
                "Try asking: Which security controls protect a local workspace? Or compare the "
                "overview with the release notes and cite the supporting files."
            ),
        },
    ]
