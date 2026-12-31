from chat_with_docs.metrics_registry import increment, snapshot


def test_metrics_registry_accumulates_labeled_counters(tmp_path, monkeypatch):
    monkeypatch.setenv("METRICS_STORE_FILE", str(tmp_path / "metrics.json"))
    increment("api.requests", workspace="workspace-a")
    increment("api.requests", workspace="workspace-a")
    assert snapshot()["api.requests|workspace=workspace-a"] == 2
