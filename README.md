# RAG 召回率评测与优化 · 生产链路版

一套**能真跑起来**的 RAG 召回评测闭环：真实 embedding 模型 + 真实向量库 + 真实搜索引擎 + 真实重排模型。

目的不是"跑个 demo"，而是回答一个工程问题：**我加的优化，到底有没有用？**

> 教材版在 `RAG召回率评测与优化-3天实战手册.md`（零依赖版，用来理解指标）；
> 本仓库的 `code/` 是生产链路版，两者共用同一套指标和评测集。

---

## 为什么需要这个东西

RAG 答得不好，大多数时候不是大模型的问题，是**召回没把正确的那段捞上来**。

但"召回效果不好"是个模糊的抱怨。要变成能决策的信息，必须拆成数字：

- 是压根没捞到，还是捞到了但排在第 8 名？
- 是 10 条里 1 条错，还是 5 条里 4 条对但排序全乱？
- 加了 BM25 之后，是变好了还是变差了？差多少？哪一条变差？

没有这套评测，所有优化都是凭感觉。

---

## 架构

```
                        ┌─────────────────────┐
   用户 query ─────────▶│  query 改写（规则）  │
                        └──────────┬──────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   ▼                               ▼
        ┌──────────────────┐            ┌──────────────────┐
        │  bge-m3 向量化    │            │  Elasticsearch   │
        │  (SiliconFlow)   │            │  BM25 字面检索    │
        └────────┬─────────┘            └────────┬─────────┘
                 ▼                               ▼
        ┌──────────────────┐            ┌──────────────────┐
        │  pgvector Top-20 │            │   ES Top-20      │
        │  (HNSW + 余弦)    │            │  (match 查询)     │
        └────────┬─────────┘            └────────┬─────────┘
                 └───────────────┬───────────────┘
                                 ▼
                      ┌────────────────────┐
                      │  RRF 融合 → Top-20  │
                      └─────────┬──────────┘
                                ▼
                      ┌────────────────────┐
                      │ bge-reranker 精排   │
                      │      → Top-10       │
                      └─────────┬──────────┘
                                ▼
                      ┌────────────────────┐
                      │ 5 指标 × 4 个 K 评测 │
                      └────────────────────┘
```

每一层都能单独开关（`use_bm25` / `use_rerank` / `use_expand`），这样才能做**单变量消融**。

---

## 实测结果

语料 29 篇电商运营知识库文档，评测集 25 条（含 12 条口语化表达）。K = 10。

| 方案 | Recall@1 | Δ | Recall@5 | MRR@10 | 结论 |
|---|---|---|---|---|---|
| A. 纯向量（bge-m3 + pgvector） | **1.000** | — | 1.000 | 1.000 | 基准 |
| B. + BM25 混合召回 | 0.960 | **-4.0pt** | 1.000 | 0.973 | **变差** |
| C. + bge-reranker 重排 | 0.960 | +0.0pt | 1.000 | 0.980 | 无显著变化 |
| D. + query 改写 | 1.000 | +4.0pt | 1.000 | 1.000 | 有效 |

难例集（12 条：多 gold / 强干扰 / 抽象口语）：

| 方案 | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| A / B / C / D | 0.875 | 1.000 | 1.000 | 1.000 |

> `0.875` 不是检索失败。12 条里有 3 条是**多 gold**，Top-1 只能放一条，数学上限就是 `(9 + 3×0.5) / 12 = 0.875`。多 gold 评测必须看 R@3/R@5。

---

## 三条真实结论

**1. 换了好模型，评测集会饱和，瓶颈从模型转移到评测集**

玩具版（字符 bigram + TF-IDF）基线 R@1 只有 0.792，badcase 一抓一大把。
换成 bge-m3 之后，25 条合成数据全部第 1 名 —— 消融做不出区分度了。

所以又补了一套 12 条难例（多 gold、强干扰、抽象口语）。**评测集的设计难度，往往比模型选型更决定你能不能看出问题。**

**2. 混合检索不是银弹：中文分词没配好，BM25 是负资产**

B 组 R@1 从 1.000 掉到 0.960。逐条定位，唯一受损样本是：

```
Q21 「货架上的东西怎么摆有要求吗」 gold = D27
A 纯向量  → 第 1 名
B +BM25   → 第 3 名    Top3 = D09, D06, D27
```

根因：ES 8 默认的 `standard` 分析器把中文切成**单字**。
"的 / 上 / 东 / 西" 这些字在 D09（盘点频次）、D06（入驻资质）里大量出现，BM25 给了高分，RRF 融合把向量的正确排序稀释了。

**修法不是改代码，是装 IK 分词插件、mapping 改 `ik_max_word`。在此之前，混合检索不要默认开。**

**3. 重排救不了"没捞到"，也救不了"被噪声挤走"**

C 组加了 bge-reranker-v2-m3，MRR 从 0.973 回到 0.980，但 R@1 仍是 0.960 —— Q21 的正解本来在第 3，重排后还是第 3。

同时它还能**反向伤害**：

```
Q16 「客户一直不满意该找谁」 gold = D08（投诉升级流程）
A 纯向量  → 第 1 名
C +rerank → 第 2 名    Top3 = D23, D08, D11
```

D23 是「客服话术规范」，和"不满意"语义很近，重排模型判它更相关，但它答不了"该找谁升级"。

**结论：重排只能改善"已经捞到但排错"的情况。加它之前，先用数据证明前一层已经能把正解捞进候选池。**

---

## 快速开始

### 前置条件

- Docker Desktop
- Python 3.11+
- SiliconFlow API Key（[注册](https://siliconflow.cn)后创建，用于 embedding 和 rerank）

### 1. 起数据库

```powershell
docker run -d --name rag-pg -p 5433:5432 `
  -e POSTGRES_PASSWORD=ragpass -e POSTGRES_DB=rag `
  pgvector/pgvector:pg16

docker run -d --name rag-es -p 9200:9200 `
  -e discovery.type=single-node `
  -e xpack.security.enabled=false `
  -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" `
  elasticsearch:8.13.4
```

首次拉镜像约 2.5GB，ES 启动需要 20–40 秒。

### 2. 装依赖

```powershell
python -m pip install "psycopg[binary]" numpy -i https://pypi.org/simple
```

> 代码不用 `elasticsearch` 客户端，直接走 REST。原因：8.x 服务端会拒绝 9.x 客户端的版本协商头（`compatible-with=9` 返回 400）。**要掌握的是 DSL，不是某个客户端版本。**

### 3. 配 Key（只从环境变量读，不写进代码）

```powershell
[Environment]::SetEnvironmentVariable('SILICONFLOW_API_KEY','sk-你的key','User')
```

### 4. 跑评测

```powershell
cd code
python run_eval.py                 # 建索引 + 跑 25 条基线
python run_eval.py --compare       # A/B/C/D 消融 + 导出 CSV
python run_eval.py --hard          # 切换 12 条难例集
python run_eval.py --qid=Q21       # 只跑一条，调试新样本用
python run_eval.py --rebuild       # 文档改了才需要，强制重建索引
```

首次运行会调 embedding API 建索引（29 篇文档，约 200 tokens）。之后向量有磁盘缓存（`code/cache/embed_cache.json`），重跑不重复计费。

---

## 目录结构

```
code/
├── config.py        连接串、模型名，Key 只从环境变量读
├── http_util.py     标准库 HTTP 客户端（429/5xx 指数退避）
├── sf_client.py     SiliconFlow embedding / rerank + 磁盘缓存 + 用量统计
├── vector_store.py  pgvector：建表 / upsert / HNSW / 余弦检索
├── search_store.py  Elasticsearch：mapping / bulk / match（REST 直连）
├── rag_core.py      RRF 融合 / query 改写 / HybridRetriever 编排 / 切块
├── metrics.py       5 个指标 + 批量宏平均
├── data.py          29 篇语料 + 25 条基础评测集
├── data_hard.py     12 条难例（多 gold / 强干扰 / 抽象口语）
├── run_eval.py      入口：建索引 → 检索 → 指标 → 消融表 → CSV
├── results/         逐条明细 CSV（Excel 可直接打开）
└── cache/           embedding 缓存（已 gitignore）
```

---

## 指标口径

| 指标 | 公式 | 看什么 |
|---|---|---|
| Recall@K | `|top_k ∩ gold| / |gold|` | 正确内容有没有进候选池 |
| Precision@K | `|top_k ∩ gold| / k` | 检索器有没有乱塞无关内容 |
| HitRate@K | 命中即 1，否则 0 | 单 gold 时等于 Recall@K |
| MRR@K | `1 / 第一个命中的名次` | 正确内容排得靠不靠前 |
| nDCG@K | `DCG / IDCG`，DCG 按 `1/log2(rank+1)` 折损 | 多条 gold 时的排序质量 |

**汇报至少三个数：Recall@1、Recall@5、MRR@10。** 只报一个等于没报 —— 单 gold 评测集里 R@5 很容易 0.95+，看着漂亮，其实只说明"捞到了"，不说明"能直接用"。

---

## 离生产还差什么

当前是**可运行的工程原型**，不是生产系统。上线前必须补：

| 项 | 现状 | 生产做法 |
|---|---|---|
| 中文分词 | ES `standard`，切单字（已知会掉分） | 装 IK 插件，`ik_max_word` |
| 切分粒度 | 按字符窗口硬切 | 按标题/段落切，chunk 前拼文档标题 |
| 高可用 | 单容器单节点 | ES 3 节点 + 副本，PG 主从 |
| Embedding 服务 | 直连 API | 独立服务 + 限流 + 熔断 + 批量 |
| 重排 | 逐条调用 | 批量接口，延迟可降一半以上 |
| 编排 | 手工 `docker run` | docker-compose 或 K8s |
| 监控 | 只有用量打印 | QPS / P99 / 召回率 / 成本，接 Prometheus |
| 评测 | 手动跑脚本 | 进 CI，指标跌了拦住合并 |
| 评测集 | 25 + 12 条合成数据 | 100–200 条真实日志抽样，难例占 20–30% |

---

## 文档

- [`RAG召回率评测与优化-3天实战手册.md`](RAG召回率评测与优化-3天实战手册.md) —— 从指标定义到归因方法，含手算示例和十个常见坑
- [`README-真实链路版.md`](README-真实链路版.md) —— 工程实现细节、环境踩坑记录、报错排查表

---

## License

MIT
