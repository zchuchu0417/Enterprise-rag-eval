# 真实链路版：SiliconFlow + pgvector + Elasticsearch

> 这一份是 `code/` 目录的工程说明。方法论（分层指标、评测集、归因、数据飞轮、生产化清单）在
> `企业生产级RAG评测.md`，两者配合看：
> 主文档讲「为什么这么评、怎么持续评」，这里讲「怎么跑起来」。

---

## 1. 这条链路和之前的玩具版差在哪

| 环节 | 玩具版（v1） | 真实版（v2，当前） |
|---|---|---|
| 向量 | 手写 TF-IDF + 字符 bigram | **SiliconFlow `BAAI/bge-m3`**，1024 维 |
| 向量库 | Python 列表暴力遍历 | **PostgreSQL + pgvector**，HNSW 索引 |
| 关键词 | 手写 BM25 | **Elasticsearch 8.13**，`match` 查询 |
| 重排 | 词覆盖打分 | **`BAAI/bge-reranker-v2-m3`** cross-encoder |
| 融合 | RRF（保留） | RRF（保留，业界标准做法） |
| 缓存 | 无 | 向量磁盘缓存，重跑不重复计费 |

```
query
  │
  ├─[可选] query 改写（规则版，可替换为 LLM）
  │
  ├─→ bge-m3 embedding ──→ pgvector 余弦召回 Top-20
  │
  └─→ Elasticsearch BM25 ─→ 关键词召回 Top-20
                              │
                              ▼
                         RRF 融合
                              │
                              ▼
                  bge-reranker 精排 Top-10
                              │
                              ▼
                        评测指标
```

---

## 2. 环境现状（本机已就绪）

| 组件 | 状态 |
|---|---|
| Python 3.13 | 已装 `numpy 2.5.5`、`psycopg 3.3.9`、`elasticsearch 9.5.1`（未使用） |
| Docker | 29.5.2，容器运行中 |
| `rag-pg` | pgvector/pgvector:pg16，端口 `5433 -> 5432` |
| `rag-es` | elasticsearch:8.13.4，端口 `9200` |
| SiliconFlow Key | 已写入用户环境变量 `SILICONFLOW_API_KEY` |

检查容器：

```powershell
docker ps --filter "name=rag-"
```

容器没了就重新起（数据会重建，脚本会自动重灌索引）：

```powershell
docker run -d --name rag-pg -p 5433:5432 -e POSTGRES_PASSWORD=ragpass -e POSTGRES_DB=rag pgvector/pgvector:pg16
docker run -d --name rag-es -p 9200:9200 -e discovery.type=single-node -e xpack.security.enabled=false -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" elasticsearch:8.13.4
```

---

## 3. 密钥管理（重点）

代码里**没有任何地方写死 Key**，只从环境变量读：

```python
# config.py
key = os.getenv("SILICONFLOW_API_KEY")
```

设置方式：

```powershell
# 当前窗口临时生效
$env:SILICONFLOW_API_KEY = "sk-..."

# 永久生效（写入用户环境变量，不落项目文件）
[Environment]::SetEnvironmentVariable('SILICONFLOW_API_KEY','sk-...','User')
```

**安全提醒**：你这次的 Key 已经在聊天里明文出现过，建议现在就去
SiliconFlow 控制台 → API 密钥，**删除旧 Key、生成新 Key**，再按上面方式设置。
密钥一旦进过聊天记录、截图、日志，就应当视为已泄露。

---

## 4. 怎么跑

```powershell
cd "D:\豆包资料\RAG召回评测3天速成\code"
$env:PYTHONIOENCODING = "utf-8"
$env:SILICONFLOW_API_KEY = [Environment]::GetEnvironmentVariable('SILICONFLOW_API_KEY','User')

python run_eval.py                   # 基础集 25 条：建索引 + 跑基线
python run_eval.py --compare         # 基础集：A/B/C/D 消融 + 导出 CSV
python run_eval.py --hard --compare  # 难例集 12 条：多 gold + 强干扰
python run_eval.py --rebuild         # 强制重建索引（改了语料时用）
```

第一次跑会调用 embedding API 建索引（29 篇文档，2 个批次）；之后自动复用。
语料内容、模型、维度或索引名变化时，指纹校验会触发重建；一致时日志显示
「索引已存在且指纹一致，跳过重建」。

---

## 5. 文件结构

```
code/
├── config.py        连接串、模型名、Key 读取
├── http_util.py     标准库 HTTP 客户端（带重试）
├── sf_client.py     embedding / rerank + 缓存 + 可解释的用量统计
├── vector_store.py  pgvector 封装（建表、写入、HNSW、余弦检索）
├── search_store.py  Elasticsearch 封装（mapping、bulk、match 检索）
├── rag_core.py      RRF 融合、query 改写、HybridRetriever 编排
├── evaluator.py     只依赖 search 函数约定的独立评测器
├── data.py          29 篇语料 + 25 条基础评测集
├── data_hard.py     难例评测集（12 条）
├── metrics.py       指标（P@K 分母固定为 K）
├── run_eval.py      命令行入口：组件组装、展示与导出
├── tests/           无数据库、无 API 的单元测试
├── cache/           embedding 缓存（命中时不发起请求）
└── results/         逐条明细 CSV
```

---

## 6. 实测结果

### 基础集（25 条，合成数据）

| 方案 | R@1 | R@5 | MRR@10 | 结论 |
|---|---|---|---|---|
| A. 纯向量（bge-m3） | **1.000** | 1.000 | 1.000 | 基准 |
| B. +BM25 混合 | 0.960 | 1.000 | 0.973 | **变差 -4.0pt** |
| C. +bge-reranker | 0.960 | 1.000 | 0.980 | 无变化 |
| D. +query 改写 | **1.000** | 1.000 | 1.000 | 追平基线 |

### 难例集（12 条，含 3 条多 gold）

| 方案 | R@1 | R@3 | R@5 | MRR@10 |
|---|---|---|---|---|
| A / B / C / D | 0.875 | 1.000 | 1.000 | 1.000 |

难例集的 0.875 不是检索失败：3 条多 gold 的 query，Top-1 最多只能命中 1 条，
R@1 的数学上限就是 `(9 + 3×0.5) / 12 = 0.875`。**多 gold 的评测要看 R@3/R@5，不能看 R@1。**

---

## 7. 三个真实结论

### 结论 1：换成真实模型，基线从 0.79 跳到 1.00

玩具版（TF-IDF）基线是 0.792，换成 bge-m3 后直接 1.000。

这说明两件事：
- 玩具版的「弱向量」严重低估了真实 embedding 的语义能力；
- **你的合成评测集太简单了**。25 条合成 query 与 29 篇文档同源，真实模型很容易全部命中。

真实项目的评测集必须来自真实日志，否则你会得到一个「离线满分、线上崩盘」的系统。

### 结论 2：加 BM25 反而掉 4.0 个点

具体是 Q21「货架上的东西怎么摆有要求吗」：纯向量排第 1，混合后掉到第 3。

根因：ES 默认的 `standard` 分析器把中文切成**单字**，「个 / 的 / 有」这类高频字在 BM25 里大量计分，把真正相关的 D27（门店陈列规范）挤下去了。RRF 融合时，噪声排序稀释了向量的正确排序。

**生产环境必须装 IK 分词插件**，`mapping` 改成 `"analyzer": "ik_max_word"`。在这之前，混合检索不要默认开启。

### 结论 3：rerank 没能在已排序正确的数据上产生增益

C 组（+reranker）和 B 组一样是 0.960，没有把 Q21 救回来。

符合预期：rerank 只能「在候选池里重新排序」，它救不了「候选池里根本没有正确项」的问题；而当候选池已经正确、只是排序被 BM25 带偏时，reranker 的判断也受限于它自己的信号强度。

**手段要对症**——这条在真实链路上同样成立。

---

## 8. 和教材的对应关系

| 教材里的概念 | 在代码里的位置 |
|---|---|
| `Recall@K` / `MRR` / `nDCG` | `metrics.py`；`Precision@K` 分母固定为 K |
| gold 标注口径 | `data.py` / `data_hard.py` 的第三列 |
| 失败四分类 | `results/*.csv` 的「首个命中名次」列 |
| RRF 融合 | `rag_core.rrf_fuse` |
| query 改写 | `rag_core.expand_query`（规则版，可换 LLM） |
| 两阶段检索 | `HybridRetriever.search`：先 20 后 10 |
| chunk 优化 | `rag_core.chunk_text`（当前语料太短，未启用） |

---

## 9. 上生产还缺什么

按优先级：

1. **IK 分词**：`elasticsearch-plugin install analysis-ik`，重启容器，mapping 改 `ik_max_word`
2. **chunk 级索引**：把长文档切块，gold 标 `chunk_id`；`vector_store` 表加 `doc_id` 字段做溯源
3. **批量 rerank**：当前逐条调用，生产可一次传 50 条候选
4. **超时与降级**：embedding 超时要有兜底（返回空 + 告警），不能阻塞主链路
5. **评测进 CI**：每次改检索逻辑跑全量，R@1 掉超 1pt 拦住合并
6. **成本监控**：`sf_client.usage_snapshot()` 统计成功调用、缓存命中、输入字符和响应中真实存在的 token usage；缺失 usage 时不做估算，生产成本以服务商账单为准并接 Prometheus

---

## 10. 常见报错

| 报错 | 原因 | 处理 |
|---|---|---|
| `没有找到 SILICONFLOW_API_KEY` | 环境变量没设 | 按第 3 节设置，注意新开窗口要重设 |
| `Elasticsearch 在 90s 内没有就绪` | 容器没起或内存不足 | `docker logs rag-es`，确认 `-Xms1g` 够用 |
| `HTTP 400 media_type_header_exception` | 用了 elasticsearch 9.x 客户端连 8.x | 本项目已改用 REST 直连，不会再出现 |
| `ModuleNotFoundError: numpy` | 依赖没装 | `pip install --index-url https://pypi.org/simple numpy psycopg[binary]` |
| embedding 很慢 | 首次冷启动 / 网络抖动 | 有缓存，第二次会快很多 |
