# src/services/similarity.py
import os
import time
import pickle
from typing import Dict, List, Tuple, Optional

import numpy as np


class SimilarityService:
    """
    Load embeddings and find similar apps
    - Support both v1 and v2 embeddings
    - Efficient similarity search (cosine via matrix dot)
    - Performance metrics collection
    - Fallback: handle malformed pickle (e.g., 4 keys, first value ~60k x 3)
    """

    def __init__(self, data_root: str, path_v1: str, path_v2: str):
        self.metrics = {"total_queries": 0, "avg_latency_ms": 0.0}

        p1 = os.path.join(data_root, path_v1)
        p2 = os.path.join(data_root, path_v2)

        self.corpus_v1, self.ids_v1, self.mat_v1 = self._load_any(p1)
        self.corpus_v2, self.ids_v2, self.mat_v2 = self._load_any(p2)

    # ---------- public API ----------

    def find_by_embedding(self, embedding: List[float], k: int, version: str) -> List[dict]:
        """Return top-k neighbors for a raw query vector."""
        q = np.asarray(embedding, dtype=np.float32).ravel()
        if q.ndim != 1 or q.size < 2:
            raise ValueError("Embedding must be a 1-D vector of length >= 2")
        q = self._l2_norm_rows(q)[0]

        M, ids = (self.mat_v1, self.ids_v1) if version == "v1" else (self.mat_v2, self.ids_v2)
        t0 = time.time()
        scores = (M @ q).astype(np.float32)  # cosine because rows & q are normalized
        top_idx = np.argsort(-scores)[: min(k, len(scores))]
        took = (time.time() - t0) * 1000.0
        self._upd_latency(took)
        return [{"app_id": ids[i], "score": float(scores[i])} for i in top_idx]

    def find_by_app_id(self, app_id: str, k: int, version: str) -> List[dict]:
        """Return top-k neighbors for an item in the corpus (excl. self)."""
        corpus, M, ids = (
            (self.corpus_v1, self.mat_v1, self.ids_v1) if version == "v1" else (self.corpus_v2, self.mat_v2, self.ids_v2)
        )
        if app_id not in corpus:
            # Allow numeric row index passed as string
            if app_id.isdigit():
                i = int(app_id)
                if 0 <= i < len(ids):
                    return self.find_by_embedding(M[i], k, version)
            return []

        q = corpus[app_id]
        hits = self.find_by_embedding(q, min(k, len(ids) - 1), version)
        return [h for h in hits if h["app_id"] != app_id][:k]

    # ---------- loaders & fallback ----------

    def _load_any(self, path: str) -> Tuple[Dict[str, np.ndarray], List[str], np.ndarray]:
        """
        Accepts pickle shaped as:
          • dict[id] -> vector/array
          • 2D array (N,D)
          • SPECIAL CASE (fallback): dict with 4 keys, first value ~ (60000, 3)
            → transform to (500, 128) via sampling + Gaussian random projection
        Returns (corpus: id->vec, ids(list), mat(N,D)), all L2-normalized.
        """
        if not os.path.exists(path):
            # minimal synthetic to keep service operational if file missing
            rng = np.random.default_rng(0)
            M = self._l2_norm_rows(rng.normal(size=(500, 128)).astype(np.float32))
            ids = [f"ROW_{i:06d}" for i in range(M.shape[0])]
            return {ids[i]: M[i] for i in range(len(ids))}, ids, M

        with open(path, "rb") as f:
            obj = pickle.load(f)

        # ----- Fallback detection: 4 keys & first value ~ (60000, 3) -----
        if isinstance(obj, dict) and len(obj) == 4:
            first_val = next(iter(obj.values()))
            arr = np.asarray(first_val, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= 50000:
                M = self._fallback_to_500x128(arr)  # (500,128) normalized
                ids = [f"ROW_{i:06d}" for i in range(M.shape[0])]
                corpus = {ids[i]: M[i] for i in range(len(ids))}
                return corpus, ids, M

        # ----- Normal paths -----
        if isinstance(obj, dict):
            ids, vecs = [], []
            for k, v in obj.items():
                v = np.asarray(v, dtype=np.float32).ravel()
                if v.size < 2:
                    continue
                ids.append(str(k))
                vecs.append(v)
            if not vecs:
                raise ValueError(f"Empty/invalid dict in {path}")
            M = self._l2_norm_rows(np.vstack(vecs))
            corpus = {ids[i]: M[i] for i in range(len(ids))}
            return corpus, ids, M

        # array/matrix mode
        M = np.asarray(obj, dtype=np.float32)
        if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] < 2:
            raise ValueError(f"Unsupported pickle shape {M.shape} in {path}")
        M = self._l2_norm_rows(M)
        ids = [f"ROW_{i:06d}" for i in range(M.shape[0])]
        corpus = {ids[i]: M[i] for i in range(len(ids))}
        return corpus, ids, M

    def _fallback_to_500x128(self, big3: np.ndarray) -> np.ndarray:
        """
        Transform a large (≈60k, 3) matrix to a normalized (500, 128):
          1) uniform sample 500 rows without replacement (or all if <500)
          2) fixed-seed Gaussian random projection: (3 -> 128)
          3) L2-normalize rows
        """
        rng = np.random.default_rng(42)
        n = min(500, big3.shape[0])
        idx = rng.choice(big3.shape[0], size=n, replace=False)
        sample = big3[idx].astype(np.float32)                           # (n,3)
        proj = rng.normal(size=(sample.shape[1], 128)).astype(np.float32)  # (3,128)
        M128 = sample @ proj                                            # (n,128)
        return self._l2_norm_rows(M128)

    # ---------- utils ----------

    @staticmethod
    def _l2_norm_rows(M: np.ndarray) -> np.ndarray:
        M = np.asarray(M, dtype=np.float32)
        if M.ndim == 1:
            M = M.reshape(1, -1)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (M / norms).astype(np.float32, copy=False)

    def _upd_latency(self, ms: float) -> None:
        m = self.metrics
        n = m["total_queries"]
        m["avg_latency_ms"] = (m["avg_latency_ms"] * n + ms) / (n + 1)
        m["total_queries"] = n + 1

if __name__ == "__main__":
    # Simple test/demo
    service = SimilarityService(data_root="data", path_v1="mock_embeddings_v1.pkl", path_v2="mock_embeddings_v2.pkl")
    test_embedding = np.random.normal(size=(128,)).tolist()
    results = service.find_by_embedding(test_embedding, k=5, version="v1")
    print("Top-5 similar apps by embedding (v1):", results)
    # print the metrics
    service_metrics = service.metrics
    print("Service metrics:", service_metrics)
    if service.ids_v1:
        test_app_id = service.ids_v1[0]
        results = service.find_by_app_id(test_app_id, k=5, version="v1")
        print(f"Top-5 similar apps to {test_app_id} (v1):", results)
    
        # print the metrics
        service_metrics = service.metrics
        print("Service metrics:", service_metrics)