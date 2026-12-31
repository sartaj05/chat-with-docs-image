import json
from datetime import datetime, timedelta, timezone

from chat_with_docs.share_links import (
    create_share_link,
    list_share_links,
    load_shared_document_text,
    record_share_access,
    resolve_share_token,
    revoke_share_link,
)


def test_share_link_is_hashed_expiring_and_revokeable(tmp_path):
    documents_path = tmp_path / "documents.json"
    documents_path.write_text(
        json.dumps([
            {"page_content": "private body", "metadata": {"file_name": "report.txt"}},
            {"page_content": "other body", "metadata": {"file_name": "other.txt"}},
        ]),
        encoding="utf-8",
    )
    links_path = tmp_path / "share_links.json"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    link = create_share_link(
        links_path,
        workspace_id="alice",
        collection_name="research",
        file_name="report.txt",
        documents_path=documents_path,
        expires_in_minutes=60,
        permission="download",
        base_url="https://example.test",
        now=now,
    )

    raw = links_path.read_text(encoding="utf-8")
    assert link["url"].startswith("https://example.test?share=")
    assert link["token"] not in raw
    assert resolve_share_token(links_path, link["token"], now=now) is not None
    assert link["permission"] == "download"
    assert load_shared_document_text(link) == "private body"
    assert list_share_links(links_path, workspace_id="alice", now=now)[0]["share_id"] == link["share_id"]
    assert list_share_links(links_path, workspace_id="alice", now=now)[0]["access_count"] == 1
    assert record_share_access(links_path, link["share_id"], action="download")
    assert list_share_links(links_path, workspace_id="alice", now=now)[0]["access_count"] == 2
    assert resolve_share_token(links_path, link["token"], now=now + timedelta(hours=2)) is None

    assert revoke_share_link(links_path, link["share_id"])
    assert resolve_share_token(links_path, link["token"], now=now) is None
