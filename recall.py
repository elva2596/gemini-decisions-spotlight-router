"""Fast local recall (BM25 + resumable disk-cached Gemini Embedding) and exact-match cache."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from client_pool import get_genai_client
from cta_catalog import CTA_BY_ID, CTA_CATALOG, DOMAINS

_WORD_RE = re.compile(r"[a-z0-9_+#.-]+", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_RETRY_DELAY_RE = re.compile(r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry in\s+)(\d+(?:\.\d+)?)s", re.IGNORECASE)

CACHE_FILE = Path(__file__).resolve().parent / ".cta_embeddings_cache.npz"


def tokenize(text: str) -> list[str]:
    """Lightweight bilingual tokenizer (English words + CJK unigrams & bigrams)."""
    lowered = text.lower()
    tokens: list[str] = _WORD_RE.findall(lowered)
    for seq in _CJK_RE.findall(lowered):
        # Unigrams + bigrams capture Chinese intent without requiring external segmentation packages
        tokens.extend(list(seq))
        if len(seq) > 1:
            tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))
    return tokens


def _normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "Quota exceeded" in msg


def _parse_retry_delay(exc: Exception, default_sec: float = 62.0) -> float:
    m = _RETRY_DELAY_RE.search(str(exc))
    if m:
        try:
            # Add a small safety buffer beyond server's reported retryDelay
            return max(5.0, float(m.group(1)) + 2.0)
        except ValueError:
            pass
    return default_sec


class LocalRecallEngine:
    """In-memory fast recall over all 250 WorkSpace Hub CTAs with resumable disk-cached embeddings."""

    def __init__(self) -> None:
        self.ctas = CTA_CATALOG
        self.corpus_texts: list[str] = []
        self.exact_cache: dict[str, str] = {}

        tokenized_corpus: list[list[str]] = []
        for cta in self.ctas:
            domain_name = DOMAINS[cta["domain"]]["name"]
            examples_str = " ".join(cta["examples"])
            param_desc = " ".join(
                f"{k} {v.get('description', '')} {v.get('description_zh', '')}"
                for k, v in cta["params"].items()
            )
            full_text = (
                f"{cta['title']} {domain_name} {cta['description']} {cta.get('description_zh', '')} "
                f"{examples_str} {param_desc} {cta['id'].replace('_', ' ')}"
            )
            self.corpus_texts.append(full_text)
            tokenized_corpus.append(tokenize(full_text))

            # Seed Layer-0 fast cache ONLY with no-param CTA exact titles (ZH & EN) for instant demo hits
            if not cta["params"]:
                self.exact_cache[_normalize_query(cta["title_zh"])] = cta["id"]
                self.exact_cache[_normalize_query(cta["title_en"])] = cta["id"]
                self.exact_cache[_normalize_query(cta["title"])] = cta["id"]

        self.bm25 = BM25Okapi(tokenized_corpus)

        # Embedding index state (disk-cached & resumable across Free Tier 100 RPM limits)
        self._embed_model = "gemini-embedding-001"
        self._corpus_hash = self._compute_corpus_hash()
        self._lock = threading.RLock()
        self._partial_vecs: list[list[float]] = []
        self._embed_vectors: np.ndarray | None = None
        self._build_thread: threading.Thread | None = None
        self._build_state: str = "idle"  # idle | building | waiting_quota | ready | error
        self._retry_at: float = 0.0
        self._last_error: str | None = None

        self._load_disk_cache()

    def _compute_corpus_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self._embed_model.encode("utf-8"))
        for text in self.corpus_texts:
            h.update(b"\x00")
            h.update(text.encode("utf-8"))
        return h.hexdigest()[:16]

    @staticmethod
    def _normalize_matrix(vecs: list[list[float]]) -> np.ndarray:
        mat = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def _load_disk_cache(self) -> None:
        if not CACHE_FILE.exists():
            return
        try:
            data = np.load(CACHE_FILE, allow_pickle=False)
            saved_hash = str(data["corpus_hash"].item())
            if saved_hash != self._corpus_hash:
                return
            vecs = data["vectors"]
            if vecs.ndim != 2 or vecs.shape[0] == 0:
                return
            count = min(int(vecs.shape[0]), len(self.corpus_texts))
            self._partial_vecs = vecs[:count].tolist()
            if count == len(self.corpus_texts):
                self._embed_vectors = self._normalize_matrix(self._partial_vecs)
                self._build_state = "ready"
        except Exception:
            # Corrupted or incompatible cache file; ignore and rebuild cleanly
            self._partial_vecs = []
            self._embed_vectors = None

    def _save_disk_cache(self, vecs: list[list[float]]) -> None:
        if not vecs:
            return
        try:
            mat = np.array(vecs, dtype=np.float32)
            tmp_path = CACHE_FILE.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_path, corpus_hash=self._corpus_hash, vectors=mat)
            tmp_path.replace(CACHE_FILE)
        except Exception:
            pass

    def get_embedding_status(self) -> dict[str, Any]:
        with self._lock:
            total = len(self.corpus_texts)
            built = total if self._embed_vectors is not None else len(self._partial_vecs)
            retry_in = max(0, int(round(self._retry_at - time.time()))) if self._build_state == "waiting_quota" else 0
            return {
                "state": self._build_state,
                "ready": self._embed_vectors is not None,
                "built": built,
                "total": total,
                "retry_in_sec": retry_in,
                "model": self._embed_model,
                "cached_on_disk": CACHE_FILE.exists(),
                "error": self._last_error,
            }

    def start_background_embedding_build(self, api_key: str) -> dict[str, Any]:
        """Start (or observe) a resumable background build of all 250 CTA embeddings."""
        with self._lock:
            if self._embed_vectors is not None:
                self._build_state = "ready"
            elif self._build_thread is None or not self._build_thread.is_alive():
                self._build_state = "building"
                self._last_error = None
                self._build_thread = threading.Thread(
                    target=self._build_worker,
                    args=(api_key,),
                    name="cta-embedding-builder",
                    daemon=True,
                )
                self._build_thread.start()
        return self.get_embedding_status()

    def _build_worker(self, api_key: str) -> None:
        client = get_genai_client(api_key)
        # Small batches preserve progress under Free Tier's 100 items/min quota
        batch_size = 25
        total = len(self.corpus_texts)

        while True:
            with self._lock:
                start_idx = len(self._partial_vecs)
                if start_idx >= total:
                    self._embed_vectors = self._normalize_matrix(self._partial_vecs)
                    self._build_state = "ready"
                    self._retry_at = 0.0
                    self._last_error = None
                    return
                self._build_state = "building"
                self._retry_at = 0.0

            batch = self.corpus_texts[start_idx : start_idx + batch_size]
            try:
                resp = client.models.embed_content(model=self._embed_model, contents=batch)
                new_vecs = [list(e.values) for e in resp.embeddings]
                with self._lock:
                    self._partial_vecs.extend(new_vecs)
                    snapshot = list(self._partial_vecs)
                    if len(self._partial_vecs) >= total:
                        self._embed_vectors = self._normalize_matrix(self._partial_vecs)
                        self._build_state = "ready"
                        self._last_error = None
                self._save_disk_cache(snapshot)
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    delay = _parse_retry_delay(exc, default_sec=62.0)
                    with self._lock:
                        self._build_state = "waiting_quota"
                        self._retry_at = time.time() + delay
                        self._last_error = None
                    time.sleep(delay)
                    continue
                with self._lock:
                    self._build_state = "error"
                    self._last_error = str(exc)
                return

    def check_fast_cache(self, query: str) -> dict[str, Any] | None:
        cta_id = self.exact_cache.get(_normalize_query(query))
        if cta_id:
            return CTA_BY_ID[cta_id]
        return None

    def recall_bm25(self, query: str, top_k: int = 15) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        q_tokens = tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results = [
            {**self.ctas[int(i)], "_recall_score": round(float(scores[int(i)]), 4)}
            for i in ranked_indices
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return results, round(elapsed_ms, 2)

    def recall_hybrid(
        self, query: str, api_key: str, top_k: int = 15
    ) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
        """RRF fusion of local BM25 + Gemini Embedding cosine similarity.

        If the 250-CTA embedding index is not yet built (e.g. Free Tier 100 RPM limit),
        triggers a resumable disk-cached background build and immediately falls back to
        local BM25 so the request never blocks or fails with 429.
        """
        t0 = time.perf_counter()

        with self._lock:
            cta_vecs = self._embed_vectors

        if cta_vecs is None:
            status = self.start_background_embedding_build(api_key)
            results, elapsed_ms = self.recall_bm25(query, top_k=top_k)
            status["fallback_to_bm25"] = True
            status["note"] = (
                f"Embedding 索引正在后台按限流节奏构建并持久化到本地（{status['built']}/{status['total']}），"
                "完成后再次查询即启用全量向量混合检索；本次已自动降级为本地 BM25 粗召回。"
            )
            return results, elapsed_ms, status

        # 1. BM25 ranks
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1]

        # 2. Query vector (only 1 embed call; gracefully fall back to BM25 on 429)
        try:
            client = get_genai_client(api_key)
            q_resp = client.models.embed_content(model=self._embed_model, contents=query)
            q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                results, elapsed_ms = self.recall_bm25(query, top_k=top_k)
                status = self.get_embedding_status()
                status["fallback_to_bm25"] = True
                status["note"] = "Query Embedding 触发 Free Tier 限流 (429)，本次已自动降级为本地 BM25 粗召回。"
                return results, elapsed_ms, status
            raise

        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        cos_scores = cta_vecs @ q_vec
        vec_order = np.argsort(cos_scores)[::-1]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60
        fused: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order[:40]):
            i = int(idx)
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(vec_order[:40]):
            i = int(idx)
            fused[i] = fused.get(i, 0.0) + 1.2 / (rrf_k + rank + 1)

        top_indices = sorted(fused.keys(), key=lambda i: fused[i], reverse=True)[:top_k]
        results = [
            {
                **self.ctas[i],
                "_recall_score": round(fused[i], 4),
                "_cos": round(float(cos_scores[i]), 3),
            }
            for i in top_indices
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        status = self.get_embedding_status()
        status["fallback_to_bm25"] = False
        status["note"] = f"已命中本地持久化向量索引 ({status['total']}/{status['total']})，完成 BM25 + Embedding RRF 融合召回。"
        return results, round(elapsed_ms, 2), status


recall_engine = LocalRecallEngine()
