"""
evaluator.py —— 与具体检索组件解耦的检索评测器。

这里只依赖 search(query, top_k) 这个函数约定，不 import HybridRetriever、
pgvector、Elasticsearch 或 SiliconFlow。因此同一份评测代码可以：
  · 接真实混合检索器；
  · 接未来的上下文组装器；
  · 在单元测试里接内存假检索函数，不启动 Docker、不调用 API。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from metrics import evaluate_runs, first_hit_rank

DocId = str
EvalItem = tuple[str, str, Sequence[DocId]]
SearchFn = Callable[[str, int], Sequence[DocId]]
ProgressFn = Callable[[int, int, "EvalRow"], None]


@dataclass(frozen=True)
class EvalRow:
    """一条 query 的评测明细；rank=None 表示 Top-K 内未命中。"""

    qid: str
    query: str
    gold: tuple[DocId, ...]
    rank: int | None
    top3: tuple[DocId, ...]

    @property
    def rank_for_csv(self) -> int:
        return self.rank if self.rank is not None else 999


@dataclass(frozen=True)
class EvaluationReport:
    """一次完整评测的指标与逐条明细。"""

    metrics: dict[str, float]
    rows: tuple[EvalRow, ...]
    hit_count: int

    @property
    def total(self) -> int:
        return len(self.rows)


def evaluate_search(
    search: SearchFn,
    eval_set: Sequence[EvalItem],
    *,
    top_k: int = 10,
    k_list: Sequence[int] = (1, 3, 5, 10),
    on_result: ProgressFn | None = None,
) -> EvaluationReport:
    """执行检索并计算宏平均指标。

    search 只需是一个可调用对象：search(query, top_k) -> doc_id 序列。
    返回值会被截到 top_k，避免检索器多返回结果时污染名次与命中率。
    on_result 是可选的进度回调，只负责展示，不参与指标计算。
    """
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    if not k_list or any(k <= 0 for k in k_list):
        raise ValueError("k_list 必须是非空序列，且每个 K 都大于 0")

    runs: list[tuple[list[DocId], tuple[DocId, ...]]] = []
    rows: list[EvalRow] = []
    total = len(eval_set)

    for idx, (qid, query, gold) in enumerate(eval_set, start=1):
        gold_tuple = tuple(gold)
        retrieved = list(search(query, top_k))[:top_k]
        rank = first_hit_rank(retrieved, gold_tuple)
        row = EvalRow(
            qid=qid,
            query=query,
            gold=gold_tuple,
            rank=rank,
            top3=tuple(retrieved[:3]),
        )
        runs.append((retrieved, gold_tuple))
        rows.append(row)
        if on_result is not None:
            on_result(idx, total, row)

    metrics = evaluate_runs(runs, k_list=k_list)
    hit_count = sum(
        1 for retrieved, gold in runs
        if set(retrieved) & set(gold)
    )
    return EvaluationReport(
        metrics=metrics,
        rows=tuple(rows),
        hit_count=hit_count,
    )
