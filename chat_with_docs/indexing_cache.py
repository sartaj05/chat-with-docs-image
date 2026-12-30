"""Persistent embedding cache used to avoid re-embedding unchanged chunks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from langchain_core.embeddings import Embeddings


def embedding_cache_key(namespace: str, text: str) -> str:
    digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


class CachedEmbeddings(Embeddings):
    def __init__(self, base: Embeddings, cache_path: str | Path, namespace: str) -> None:
        self.base = base
        self.cache_path = Path(cache_path)
        self.namespace = str(namespace or "default")
        self.cache: Dict[str, List[float]] = self._load_cache()
        self.cache_hits = 0
        self.cache_misses = 0

    def _load_cache(self) -> Dict[str, List[float]]:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(self.cache, file, ensure_ascii=False)
        os.replace(temporary, self.cache_path)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        results: List[List[float] | None] = [None] * len(texts)
        missing_texts: List[str] = []
        missing_indexes: List[int] = []
        for index, text in enumerate(texts):
            key = embedding_cache_key(self.namespace, text)
            vector = self.cache.get(key)
            if isinstance(vector, list) and vector:
                results[index] = [float(value) for value in vector]
                self.cache_hits += 1
            else:
                missing_texts.append(text)
                missing_indexes.append(index)
                self.cache_misses += 1
        if missing_texts:
            vectors = self.base.embed_documents(missing_texts)
            if len(vectors) != len(missing_texts):
                raise ValueError("Embedding provider returned an unexpected vector count.")
            for index, text, vector in zip(missing_indexes, missing_texts, vectors):
                numeric_vector = [float(value) for value in vector]
                self.cache[embedding_cache_key(self.namespace, text)] = numeric_vector
                results[index] = numeric_vector
            self._save_cache()
        return [vector or [] for vector in results]

    def embed_query(self, text: str) -> List[float]:
        return [float(value) for value in self.base.embed_query(text)]


def cache_namespace(provider: str, model: str) -> str:
    return f"{str(provider or 'unknown').strip()}|{str(model or 'default').strip()}"
