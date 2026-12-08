"""
run_eval.py —— 真实链路下的召回评测。

与玩具版的区别：
  · 检索走 SiliconFlow embedding + pgvector + Elasticsearch + bge-reranker
  · 第一次运行会建索引（调用 embedding API），之后自动复用
  · 向量有磁盘缓存，重跑评测不会重复计费

用法：
    python run_eval.py                # 建索引 + 跑基线
    python run_eval.py --rebuild      # 强制重建索引
    python run_eval.py --compare      # 跑消融对比 + 导出 CSV
    python run_eval.py --qid=Q25      # 只跑指定的一条 query（调试新样本用）
    python run_eval.py --hard --qid=H03   # 难例集里只跑一条
"""

from __future__ import annotations

import csv
import sys
import time
import unicodedata
from pathlib import Path

from config import EMBED_DIM, EMBED_MODEL, ES_INDEX, RERANK_MODEL
from data import DOCS, EVAL_SET
from data_hard import HARD_EVAL_SET
from metrics import evaluate_runs, first_hit_rank
from rag_core import HybridRetriever
from sf_client import usage_snapshot

TOP_K = 10
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def run_one(name: str, retriever: HybridRetriever, eval_set, verbose: bool = False):
    runs = []
    rows = []
    total = len(eval_set)
    start = time.time()

    for idx, (qid, query, gold) in enumerate(eval_set, start=1):
        retrieved = retriever.search(query, top_k=TOP_K)
        rank = first_hit_rank(retrieved, gold)
        runs.append((retrieved, gold))
        rows.append(
            {
                "qid": qid,
                "query": query,
                "gold": ",".join(gold),
                "rank": rank if rank is not None else 999,
                "top3": ",".join(retrieved[:3]),
            }
        )
        if verbose:
            rank_text = f"rank={rank}" if rank else "未命中"
            marker = "" if rank == 1 else ("  <-- 需关注" if (rank is None or rank > 3) else "")
            print(f"  {qid}  {_pad(query, 34)} gold={','.join(gold):<4} {rank_text}{marker}")
        elif idx % 6 == 0 or idx == total:
            print(f"    进度 {idx}/{total}  ({time.time() - start:.0f}s)")

    metrics = evaluate_runs(runs, k_list=(1, 3, 5, 10))
    hit = sum(1 for r, g in runs if set(r[:TOP_K]) & set(g))
    print(f"\n  [{name}] 命中率 {hit}/{len(runs)}，指标：")
    for key in ("Recall@1", "Recall@3", "Recall@5", "MRR@10", "nDCG@10"):
        print(f"    {_pad(key, 10)} {metrics[key]:.4f}")
    return metrics, rows


def export_csv(all_rows: dict[str, list[dict]], filename: str = "eval_detail.csv") -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / filename
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["方案", "query_id", "query", "gold", "首个命中名次(999=未命中)", "Top3"])
        for name, rows in all_rows.items():
            for row in rows:
                writer.writerow(
                    [name, row["qid"], row["query"], row["gold"], row["rank"], row["top3"]]
                )
    return path


def print_summary_table(results: dict[str, dict[str, float]]) -> None:
    headers = ["方案", "R@1", "ΔR@1", "R@5", "MRR@10", "结论"]
    widths = [26, 7, 8, 7, 8, 16]
    print("\n" + "=" * 84)
    print(" 消融对比（同一份评测集，每次只改一个变量）")
    print("=" * 84)
    print("".join(_pad(h, w) for h, w in zip(headers, widths)))
    print("-" * 84)

    names = list(results.keys())
    baseline = results[names[0]]
    prev = baseline
    for idx, name in enumerate(names):
        m = results[name]
        delta = (m["Recall@1"] - prev["Recall@1"]) * 100
        if idx == 0:
            verdict = "基准"
        elif delta >= 1.0:
            verdict = f"有效 +{delta:.1f}pt"
        elif delta <= -1.0:
            verdict = f"变差 {delta:.1f}pt"
        else:
            verdict = "无显著变化"

        cells = [
            name,
            f"{m['Recall@1']:.3f}",
            f"{delta:+.1f}pt" if idx else "-",
            f"{m['Recall@5']:.3f}",
            f"{m['MRR@10']:.3f}",
            verdict,
        ]
        print("".join(_pad(c, w) for c, w in zip(cells, widths)))
        prev = m

    print("-" * 84)
    last = results[names[-1]]
    print(
        f" 端到端：Recall@1 {baseline['Recall@1']:.3f} -> {last['Recall@1']:.3f}"
        f"（{((last['Recall@1'] - baseline['Recall@1']) * 100):+.1f}pt）"
        f"   MRR@10 {baseline['MRR@10']:.3f} -> {last['MRR@10']:.3f}"
    )

    print("\n Recall@1 对比：")
    for name, m in results.items():
        bar = "█" * max(1, round(m["Recall@1"] * 40))
        print(f"   {_pad(name, 24)} {bar} {m['Recall@1']:.3f}")


def validate_eval_set(eval_set) -> bool:
    """评测集静态校验：gold 必须存在、必须是非空列表、qid 必须唯一。

    这些问题不会抛异常，只会让指标悄悄变成 0 —— 比崩溃更难发现。
    """
    errors: list[str] = []
    seen_qids: set[str] = set()
    for item in eval_set:
        qid, query, gold = item[0], item[1], item[2]
        if qid in seen_qids:
            errors.append(f"{qid}: qid 重复")
        seen_qids.add(qid)
        if not isinstance(gold, (list, tuple)):
            errors.append(f"{qid}: gold 必须是列表，当前是 {type(gold).__name__}（会按字符拆开，永远不命中）")
            continue
        if not gold:
            errors.append(f"{qid}: gold 为空")
            continue
        for g in gold:
            if g not in DOCS:
                hint = ""
                if isinstance(g, str) and len(g) == 2 and g.startswith("D"):
                    hint = "（文档 id 是两位数，应该是 D0X 格式）"
                errors.append(f"{qid}: gold={g} 在语料中不存在{hint}")
    if errors:
        print("  [评测集校验失败]")
        for e in errors:
            print(f"    - {e}")
        return False
    return True


def main() -> None:
    compare = "--compare" in sys.argv
    rebuild = "--rebuild" in sys.argv
    hard = "--hard" in sys.argv
    eval_set = HARD_EVAL_SET if hard else EVAL_SET

    # --qid=Q25 只跑一条，方便新增样本时单独验证
    qid_filter = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--qid=")), None)
    if qid_filter:
        eval_set = [item for item in eval_set if item[0] == qid_filter]
        if not eval_set:
            all_ids = [item[0] for item in (HARD_EVAL_SET if hard else EVAL_SET)]
            print(f"没有找到 {qid_filter}。当前可用 id：{', '.join(all_ids)}")
            return

    if not validate_eval_set(eval_set):
        print("请先修正上述问题再跑评测。")
        sys.exit(2)

    print("=" * 84)
    print(" 真实链路配置")
    print("=" * 84)
    print(f"  embedding : {EMBED_MODEL}（{EMBED_DIM} 维，SiliconFlow）")
    print(f"  reranker  : {RERANK_MODEL}（SiliconFlow）")
    print(f"  vector db : PostgreSQL + pgvector")
    print(f"  keyword db: Elasticsearch / 索引 {ES_INDEX}")
    print(f"  数据集    : {'难例集 ' + str(len(eval_set)) + ' 条' if hard else '基础集 ' + str(len(eval_set)) + ' 条'}")

    base = HybridRetriever(DOCS, use_bm25=False, use_rerank=False, use_expand=False)
    print("\n[建索引]")
    base.build_index(force=rebuild)

    if not compare:
        print("\n" + "=" * 84)
        print(" 基线评测：纯向量召回（bge-m3 + pgvector）")
        print("=" * 84)
        run_one("基线", base, eval_set, verbose=True)
        print("\n看上面标了「需关注」的行：命中了但排在 4 名以后，或 10 条里都没找到。")
        print("下一步：python run_eval.py --compare")
        return

    configs = [
        ("A. 纯向量基线", dict(use_bm25=False, use_rerank=False, use_expand=False)),
        ("B. +BM25 混合召回", dict(use_bm25=True, use_rerank=False, use_expand=False)),
        ("C. +bge-reranker 重排", dict(use_bm25=True, use_rerank=True, use_expand=False)),
        ("D. +query 改写", dict(use_bm25=True, use_rerank=True, use_expand=True)),
    ]

    print("\n" + "=" * 84)
    print(" 逐条评测")
    print("=" * 84)

    results: dict[str, dict[str, float]] = {}
    all_rows: dict[str, list[dict]] = {}
    for name, kwargs in configs:
        retriever = base if name.startswith("A") else HybridRetriever(DOCS, **kwargs)
        print(f"\n  ── {name} ──")
        metrics, rows = run_one(name, retriever, eval_set, verbose=False)
        results[name] = metrics
        all_rows[name] = rows

    base_ranks = {r["qid"]: r["rank"] for r in all_rows[configs[0][0]]}
    final_ranks = {r["qid"]: r["rank"] for r in all_rows[configs[-1][0]]}

    print("\n" + "=" * 84)
    print(" 逐条名次（A 基线 vs D 全量优化）")
    print("=" * 84)
    for qid, query, gold in eval_set:
        b, f = base_ranks[qid], final_ranks[qid]
        b_text = f"{b}" if b != 999 else "miss"
        f_text = f"{f}" if f != 999 else "miss"
        flag = "  ★" if b != f else ""
        print(f"  {qid}  {_pad(query, 34)} 基线 {b_text:<5} -> 优化 {f_text:<5}{flag}")

    print_summary_table(results)
    path = export_csv(all_rows, "eval_detail_hard.csv" if hard else "eval_detail.csv")
    print(f"\n明细已导出：{path}")

    usage = usage_snapshot()
    print(
        f"\n[API 用量] 调用 {usage['calls']} 次，"
        f"prompt_tokens {usage['prompt_tokens']}，total_tokens {usage['total_tokens']}"
    )
    print("（query 向量有磁盘缓存，重复跑评测不会重复计费）")
    print(
        f"\n提醒：当前评测集 {len(eval_set)} 条，规模偏小；"
        "结论要放到 100+ 条真实日志上复核。"
    )


if __name__ == "__main__":
    main()
