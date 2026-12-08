"""
metrics.py —— RAG 召回评测指标，纯标准库，无第三方依赖。

设计原则：
1. 每个函数只做一件事，输入是「检索结果 id 列表」和「标注的相关 id 列表」。
2. 不依赖任何框架，方便你手改、手算、对照验证。
3. 支持一条 query 对应多个 gold（多相关文档）。

运行自测：python metrics.py
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

DocId = str


# ----------------------------------------------------------------------------
# 1. Recall@K —— 最核心的指标
# ----------------------------------------------------------------------------
def recall_at_k(retrieved: Sequence[DocId], gold: Iterable[DocId], k: int = 5) -> float:
    """召回率：前 K 个结果里，命中了多少比例的标准答案。

    recall@k = |top_k ∩ gold| / |gold|

    注意：当一条 query 只有 1 个 gold 时，Recall@K 退化成「有没有命中」，
    也就是 HitRate@K。所以单 gold 评测集下 Recall@5 很容易刷到 0.95+，
    必须同时看 Recall@1 和 MRR，否则看不出排序质量的差别。
    """
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    hit = gold_set & set(retrieved[:k])
    return len(hit) / len(gold_set)


# ----------------------------------------------------------------------------
# 2. Precision@K —— 用来发现「召回一大堆垃圾」
# ----------------------------------------------------------------------------
def precision_at_k(retrieved: Sequence[DocId], gold: Iterable[DocId], k: int = 5) -> float:
    """精确率：Precision@K = 前 K 个结果中的相关条数 / K。

    分母固定为 K。检索器不足 K 条时，缺失位置按不相关处理；
    否则只返回 2 条且都相关就会得到 1.0，掩盖结果数量不足的问题。
    """
    if k <= 0:
        raise ValueError("k 必须大于 0")
    gold_set = set(gold)
    return sum(1 for d in retrieved[:k] if d in gold_set) / k


# ----------------------------------------------------------------------------
# 3. HitRate@K —— 最直观的「有没有找到」
# ----------------------------------------------------------------------------
def hit_rate_at_k(retrieved: Sequence[DocId], gold: Iterable[DocId], k: int = 5) -> float:
    """前 K 个结果里至少命中一个 gold 就算 1，否则 0。"""
    gold_set = set(gold)
    return 1.0 if gold_set & set(retrieved[:k]) else 0.0


# ----------------------------------------------------------------------------
# 4. MRR@K —— 看「第一个正确答案排多靠前」
# ----------------------------------------------------------------------------
def mrr_at_k(retrieved: Sequence[DocId], gold: Iterable[DocId], k: int = 10) -> float:
    """Mean Reciprocal Rank（单条 query 的 RR）：1 / 第一个正确答案的名次。

    第 1 名命中 = 1.0，第 2 名 = 0.5，第 5 名 = 0.2，前 K 名都没有 = 0。
    MRR 对「答对但排在很后面」非常敏感，是召回优化最常用的调优指标之一。
    """
    gold_set = set(gold)
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0


# ----------------------------------------------------------------------------
# 5. nDCG@K —— 排序质量的行业标准指标
# ----------------------------------------------------------------------------
def ndcg_at_k(retrieved: Sequence[DocId], gold: Iterable[DocId], k: int = 10) -> float:
    """归一化折损累计增益（二值相关性版本）。

    DCG  = Σ rel_i / log2(rank_i + 1)
    IDCG = 理想排序下的 DCG（所有 gold 排在最前面）
    nDCG = DCG / IDCG

    二值相关性下它和 MRR 高度相关，但 nDCG 能同时奖励「多个 gold 都排前面」。
    如果以后做分级标注（非常相关=2 / 部分相关=1 / 不相关=0），改 gain 即可。
    """
    gold_set = set(gold)
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in gold_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ----------------------------------------------------------------------------
# 6. 批量评测：一次算完所有指标
# ----------------------------------------------------------------------------
def evaluate_runs(
    runs: Sequence[tuple[Sequence[DocId], Iterable[DocId]]],
    k_list: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """runs 是若干条 (检索结果, gold) 的列表，返回各指标的均值。"""
    results: dict[str, float] = {}
    n = len(runs)
    if n == 0:
        return results

    for k in k_list:
        results[f"Recall@{k}"] = sum(recall_at_k(r, g, k) for r, g in runs) / n
        results[f"Precision@{k}"] = sum(precision_at_k(r, g, k) for r, g in runs) / n
        results[f"HitRate@{k}"] = sum(hit_rate_at_k(r, g, k) for r, g in runs) / n
        results[f"nDCG@{k}"] = sum(ndcg_at_k(r, g, k) for r, g in runs) / n

    max_k = max(k_list)
    results[f"MRR@{max_k}"] = sum(mrr_at_k(r, g, max_k) for r, g in runs) / n
    return results


def first_hit_rank(retrieved: Sequence[DocId], gold: Iterable[DocId]) -> int | None:
    """返回第一个 gold 的名次（从 1 开始），没命中返回 None。用于看 badcase。"""
    gold_set = set(gold)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in gold_set:
            return rank
    return None


def print_metric_table(metrics: dict[str, float]) -> None:
    for name, value in metrics.items():
        print(f"  {name:<12} {value:.4f}")


# ----------------------------------------------------------------------------
# 自测
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    retrieved = ["d3", "d1", "d9", "d2"]
    gold = ["d1", "d2"]

    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert recall_at_k(retrieved, gold, 2) == 0.5      # 只命中 d1
    assert recall_at_k(retrieved, gold, 4) == 1.0      # d1、d2 都命中
    assert precision_at_k(retrieved, gold, 4) == 0.5
    assert precision_at_k(["d1", "d2"], gold, 5) == 0.4  # 不足 K 条不能算满分
    assert precision_at_k([], gold, 5) == 0.0
    assert hit_rate_at_k(retrieved, gold, 2) == 1.0
    assert mrr_at_k(retrieved, gold, 10) == 0.5        # d1 在第 2 名
    assert 0.0 < ndcg_at_k(retrieved, gold, 4) < 1.0
    assert ndcg_at_k(["d1", "d2"], gold, 2) == 1.0     # 理想排序 = 1.0

    print("metrics.py 自测通过")
    print_metric_table(evaluate_runs([(retrieved, gold)]))
