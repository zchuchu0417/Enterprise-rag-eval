"""
rag_core.py —— 召回编排层（真实项目版）。

链路：
    query
      → [可选] query 改写
      → embedding（SiliconFlow / bge-m3）
      → pgvector 向量召回 Top-20
      → Elasticsearch BM25 召回 Top-20
      → RRF 融合
      → [可选] bge-reranker 精排
      → Top-10

和玩具版的区别：这里没有 TF-IDF、没有手写 BM25、没有词覆盖重排。
每一个环节都对接真实组件，评测结论可以直接迁移到线上。
"""

from __future__ import annotations

from typing import Sequence

from config import EMBED_DIM
from search_store import EsBm25Store
from sf_client import embed_query, embed_texts, rerank
from vector_store import PgVectorStore, compute_fingerprint

# ---------------------------------------------------------------------------
# Query 改写
# ---------------------------------------------------------------------------
# 生产环境这里通常是一次 LLM 调用（query rewrite / HyDE / step-back）。
# 保留规则版的原因：可解释、零成本、方便做消融，能清楚地看到「改写」这一环值多少分。
QUERY_EXPANSIONS: dict[str, str] = {
    "退回去": "退货",
    "谁出": "承担 费用",
    "送晚": "配送超时",
    "赔多少": "赔付 标准",
    "补差价": "价格保护 补差",
    "不满意": "投诉 升级",
    "找谁": "升级 流程",
    "十点以后": "22点 夜间",
    "还能送": "配送范围",
    "啥时候到账": "结算 时间",
    "怎么处罚": "处罚 规则",
    "要什么": "要求 资质",
    "退的钱": "退款 到账",
    "几天能到账": "到账 时效 工作日",
    "东西不对": "错发漏发 商品不符",
    "怎么摆": "陈列 规范",
    "算谁的": "责任 承担",
    "丢了": "丢失 赔付",
}


def expand_query(query: str) -> str:
    extra = [target for key, target in QUERY_EXPANSIONS.items() if key in query]
    return query + (" " + " ".join(extra) if extra else "")


# ---------------------------------------------------------------------------
# RRF 融合
# ---------------------------------------------------------------------------
def rrf_fuse(
    rankings: Sequence[Sequence[str]],
    top_k: int = 20,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion：只用名次融合多路召回。

    score(d) = Σ 1 / (k + rank_i(d))

    向量分数是余弦（0~1），BM25 分数是无上界实数，直接加权要归一化 + 调权重。
    RRF 完全绕开量纲问题，是业界最常用的无参数融合方式。
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return ordered[:top_k]


# ---------------------------------------------------------------------------
# 检索器
# ---------------------------------------------------------------------------
class HybridRetriever:
    def __init__(
        self,
        docs: dict[str, str],
        use_bm25: bool = True,
        use_expand: bool = False,
        use_rerank: bool = True,
        recall_k: int = 20,
    ):
        self.docs = docs
        self.use_bm25 = use_bm25
        self.use_expand = use_expand
        self.use_rerank = use_rerank
        self.recall_k = recall_k
        self.vector_store = PgVectorStore()
        self.bm25_store = EsBm25Store()

    # ------------------------------------------------------------------
    # 建索引
    # ------------------------------------------------------------------
    def build_index(self, force: bool = False) -> None:
        fingerprint = compute_fingerprint(self.docs)
        expected = len(self.docs)

        if not force:
            try:
                vec_count = self.vector_store.count()
                bm_count = self.bm25_store.count()
                stored_fp = self.vector_store.get_fingerprint()
                if vec_count == expected and bm_count == expected and stored_fp == fingerprint:
                    print(f"  索引已存在且指纹一致（pgvector {vec_count} 条 / ES {bm_count} 条），跳过重建")
                    return
                if stored_fp and stored_fp != fingerprint:
                    print("  [索引指纹不一致] 语料/模型/索引名已变化，强制重建")
                    force = True
            except Exception:
                pass  # 表或索引不存在，继续走重建

        ids = list(self.docs)
        texts = [self.docs[i] for i in ids]

        print(f"  1/4 调用 embedding：{len(texts)} 条文本，维度 {EMBED_DIM}")
        vectors = embed_texts(texts)

        print("  2/4 写入 pgvector")
        self.vector_store.reset()
        self.vector_store.upsert(ids, texts, vectors)
        self.vector_store.build_index()
        self.vector_store.set_fingerprint(fingerprint)

        print("  3/4 写入 Elasticsearch")
        self.bm25_store.wait_until_ready()
        self.bm25_store.reset()
        self.bm25_store.bulk_index(ids, texts)

        print(f"  4/4 完成：pgvector {self.vector_store.count()} 条 / ES {self.bm25_store.count()} 条")

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 10) -> list[str]:
        q = expand_query(query) if self.use_expand else query

        q_vec = embed_query(q)
        vector_hits = self.vector_store.search(q_vec, top_k=self.recall_k)
        # 同分时按 id 排序，保证重跑评测名次一致（否则 MRR 会抖动）
        vector_hits = sorted(vector_hits, key=lambda x: (-x[1], x[0]))
        vector_ids = [doc_id for doc_id, _ in vector_hits]

        if self.use_bm25:
            bm25_hits = self.bm25_store.search(q, top_k=self.recall_k)
            bm25_hits = sorted(bm25_hits, key=lambda x: (-x[1], x[0]))
            bm25_ids = [doc_id for doc_id, _ in bm25_hits]
            candidates = [doc_id for doc_id, _ in rrf_fuse([vector_ids, bm25_ids], top_k=self.recall_k)]
        else:
            candidates = vector_ids[: self.recall_k]

        if self.use_rerank and candidates:
            documents = [self.docs[c] for c in candidates]
            try:
                ranked = rerank(q, documents, top_n=top_k)
                if ranked:
                    return [candidates[idx] for idx, _ in ranked]
            except Exception as exc:
                # 重排失败必须降级到融合顺序，不能中断评测
                print(f"  [rerank] 调用失败，降级为 RRF 顺序：{type(exc).__name__}")
        return candidates[:top_k]


# ---------------------------------------------------------------------------
# 切分工具（真实项目的第一大杀手）
# ---------------------------------------------------------------------------
def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    """按固定字符窗口切分，带重叠。

    生产建议：按标题/段落切，并在每个 chunk 前拼上所属文档标题，
    否则「第三章 第二节」这种 chunk 单独看没有任何检索价值。
    """
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if overlap >= size:
        raise ValueError("overlap 必须小于 size")

    chunks: list[str] = []
    step = size - overlap
    for start in range(0, max(len(text) - overlap, 1), step):
        piece = text[start:start + size]
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks
