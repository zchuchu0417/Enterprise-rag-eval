"""
search_store.py —— Elasticsearch BM25 检索封装（走 REST API）。

为什么不是内存 BM25：
  · ES 自带分片、副本、持久化、增量更新
  · BM25 只是它最基础的能力，后面还能加同义词、拼音、IK 分词、function_score
  · 线上通常就是「向量库 + ES」双路召回，这里对齐真实架构

说明：这里直接用 REST 调 ES，而不是 elasticsearch-py。
      客户端 9.x 会发送 compatible-with=9 的 Accept 头，8.13 服务端会直接 400；
      而我们真正要掌握的是 DSL，不是某个客户端版本的 API。
"""

from __future__ import annotations

import json
import time

from config import ES_INDEX, ES_URL
from http_util import post_raw, request_json


class EsBm25Store:
    def __init__(self, url: str = ES_URL, index: str = ES_INDEX):
        self.url = url.rstrip("/")
        self.index = index

    # ------------------------------------------------------------------
    # 基础请求
    # ------------------------------------------------------------------
    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        return request_json(method, f"{self.url}{path}", payload, timeout=30, retries=2)

    def ping(self) -> bool:
        try:
            info = self._request("GET", "/")
            return "version" in info
        except Exception:
            return False

    def wait_until_ready(self, timeout: int = 90) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.ping():
                return
            time.sleep(2)
        raise RuntimeError(
            f"Elasticsearch 在 {timeout}s 内没有就绪，检查容器：docker logs rag-es"
        )

    # ------------------------------------------------------------------
    # 索引管理
    # ------------------------------------------------------------------
    def reset(self) -> None:
        # 索引不存在时 DELETE 会返回 404，构造一个空 JSON 让它走通
        try:
            request_json("DELETE", f"{self.url}/{self.index}", timeout=30)
        except RuntimeError as exc:
            if "404" not in str(exc):
                raise

        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "1s",
            },
            "mappings": {
                "properties": {
                    # standard 分析器对中文按单字切分。
                    # 生产环境应装 IK 分词插件，改成 "analyzer": "ik_max_word"。
                    "content": {"type": "text", "analyzer": "standard"}
                }
            },
        }
        self._request("PUT", f"/{self.index}", mapping)

    def bulk_index(self, ids: list[str], texts: list[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("ids 和 texts 长度必须一致")

        lines: list[str] = []
        for doc_id, text in zip(ids, texts):
            lines.append(json.dumps({"index": {"_index": self.index, "_id": doc_id}}))
            lines.append(json.dumps({"content": text}, ensure_ascii=False))
        body = ("\n".join(lines) + "\n").encode("utf-8")

        result = post_raw(
            f"{self.url}/_bulk",
            body,
            content_type="application/x-ndjson",
            timeout=60,
        )
        if result.get("errors"):
            first_error = next(
                (item for item in result["items"] if item.get("index", {}).get("error")),
                None,
            )
            raise RuntimeError(f"bulk 部分失败：{first_error}")

        # 强制刷新，保证写完立刻能搜到（生产一般靠 refresh_interval）
        request_json("POST", f"{self.url}/{self.index}/_refresh", timeout=30)

    def count(self) -> int:
        data = self._request("GET", f"/{self.index}/_count")
        return int(data["count"])

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        payload = {
            "query": {"match": {"content": {"query": query}}},
            "size": top_k,
            "_source": False,
        }
        data = self._request("POST", f"/{self.index}/_search", payload)
        return [
            (hit["_id"], float(hit["_score"]))
            for hit in data.get("hits", {}).get("hits", [])
        ]
