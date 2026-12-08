"""
sf_client.py —— SiliconFlow 的 embedding / rerank 客户端。

生产环境的三个必备要素，这里都有：
  1. 批量请求（一次最多 16 条，减少往返）
  2. 失败重试 + 指数退避（429 / 5xx 自动重试）
  3. 磁盘缓存（同一段文本只付一次钱，重跑评测不重复计费）
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from config import (
    API_BASE,
    EMBED_BATCH_SIZE,
    EMBED_DIM,
    EMBED_MODEL,
    RERANK_MODEL,
    get_api_key,
)
from http_util import request_json

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_FILE = CACHE_DIR / "embed_cache.json"

_usage = {"prompt_tokens": 0, "total_tokens": 0, "calls": 0}


# ---------------------------------------------------------------------------
# 通用请求：带重试
# ---------------------------------------------------------------------------
def _post(path: str, payload: dict, timeout: int = 120, retries: int = 4) -> dict:
    data = request_json(
        "POST",
        f"{API_BASE}{path}",
        payload,
        headers={"Authorization": f"Bearer {get_api_key()}"},
        timeout=timeout,
        retries=retries,
    )
    _usage["calls"] += 1
    usage = data.get("usage") or {}
    _usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    _usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    return data


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------
def _cache_key(text: str) -> str:
    """key 里必须带模型和维度，否则换模型后会静默复用旧向量。"""
    return hashlib.sha1(
        f"{EMBED_MODEL}|{EMBED_DIM}|{text}".encode("utf-8")
    ).hexdigest()


def load_cache() -> dict[str, list[float]]:
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_cache(cache: dict[str, list[float]]) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def embed_texts(
    texts: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
    use_cache: bool = True,
) -> list[list[float]]:
    """把一批文本转成向量，返回顺序与输入一致。"""
    if not texts:
        return []

    cache = load_cache() if use_cache else {}
    vectors: list[list[float] | None] = [None] * len(texts)

    pending: list[int] = []
    for idx, text in enumerate(texts):
        key = _cache_key(text)
        if use_cache and key in cache:
            vectors[idx] = cache[key]
        else:
            pending.append(idx)

    hit = len(texts) - len(pending)
    if hit:
        print(f"  [embed] 缓存命中 {hit}/{len(texts)}")

    for start in range(0, len(pending), batch_size):
        batch_idx = pending[start:start + batch_size]
        batch_texts = [texts[i] for i in batch_idx]
        data = _post(
            "/embeddings",
            {
                "model": EMBED_MODEL,
                "input": batch_texts,
                "encoding_format": "float",
            },
        )
        items = sorted(data["data"], key=lambda item: item["index"])
        if len(items) != len(batch_texts):
            raise RuntimeError(
                f"embedding 返回条数不匹配：请求 {len(batch_texts)}，返回 {len(items)}"
            )
        for local_idx, item in enumerate(items):
            global_idx = batch_idx[local_idx]
            vec = item["embedding"]
            vectors[global_idx] = vec
            if use_cache:
                cache[_cache_key(texts[global_idx])] = vec

    if use_cache:
        save_cache(cache)

    if any(v is None for v in vectors):
        raise RuntimeError("有文本没有拿到向量，检查批次返回")
    return vectors  # type: ignore[return-value]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


# ---------------------------------------------------------------------------
# Rerank
# ---------------------------------------------------------------------------
def rerank(
    query: str,
    documents: list[str],
    top_n: int | None = None,
) -> list[tuple[int, float]]:
    """对候选文档重排，返回 [(documents 里的下标, 相关性分数)]，按分数降序。"""
    if not documents:
        return []
    payload: dict = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": documents,
    }
    if top_n:
        payload["top_n"] = min(top_n, len(documents))
    data = _post("/rerank", payload, timeout=60)
    results = data.get("results") or []
    return [
        (int(item["index"]), float(item["relevance_score"]))
        for item in sorted(results, key=lambda x: -float(x["relevance_score"]))
    ]


def usage_snapshot() -> dict[str, int]:
    return dict(_usage)
