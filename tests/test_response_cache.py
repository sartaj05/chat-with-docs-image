from chat_with_docs.response_cache import ResponseCache


def test_cache_key_is_workspace_scoped():
    payload = {"query": "contract"}
    assert ResponseCache.key("search", "workspace-a", payload) != ResponseCache.key("search", "workspace-b", payload)


def test_cache_evicts_oldest_entry_when_bounded():
    cache = ResponseCache(ttl_seconds=60, max_entries=1)
    cache.set("one", 1)
    cache.set("two", 2)
    assert cache.get("one") is None
    assert cache.get("two") == 2
