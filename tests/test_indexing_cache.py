from langchain_core.embeddings import Embeddings

from chat_with_docs.indexing_cache import CachedEmbeddings, cache_namespace


class CountingEmbeddings(Embeddings):
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def test_embedding_cache_reuses_unchanged_text_and_only_embeds_new_text(tmp_path):
    base = CountingEmbeddings()
    cache_path = tmp_path / "embedding_cache.json"

    first = CachedEmbeddings(base, cache_path, cache_namespace("Ollama Offline", "nomic"))
    assert first.embed_documents(["alpha", "beta"]) == [[5.0, 1.0], [4.0, 1.0]]
    assert base.calls == [["alpha", "beta"]]

    second = CachedEmbeddings(base, cache_path, cache_namespace("Ollama Offline", "nomic"))
    assert second.embed_documents(["alpha", "gamma"]) == [[5.0, 1.0], [5.0, 1.0]]
    assert base.calls == [["alpha", "beta"], ["gamma"]]
    assert second.cache_hits == 1
    assert second.cache_misses == 1
