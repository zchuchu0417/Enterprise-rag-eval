# 企业生产级 RAG 评测

一套**分层、可归因、能持续迭代**的 RAG 评测方法论，配一个能真跑起来的检索层实现。

```
检索 Retrieval → 上下文 Context → 生成 Generation → 端到端体验
   ↓ 已实现         ↓ 方案           ↓ 方案
```

核心问题不是"RAG 怎么搭"，而是：**线上答错了，你知道是哪一层的问题吗？**

端到端准确率只能告诉你"变差了"，不能告诉你"哪层变了"。所以本项目的做法是分层评测、分层归因。

---

## 四层评测模型

| 层级 | 核心指标 | 回答什么 | 出问题的信号 |
|---|---|---|---|
| 检索 | Recall@1/5、MRR@10、nDCG | 该找的材料找到了吗 | 零结果率高、R@1 低 |
| 上下文 | Context Recall、噪声率、Token 效率 | 材料够不够、干不干净 | token 触顶、答案被截断 |
| 生成 | Faithfulness、Answer Relevance、拒答正确率 | 基于材料说得对不对 | 幻觉、跑题 |
| 端到端 | 任务完成率、一次解决率、转人工率 | 用户问题解决了吗 | 重问、放弃 |

四层缺一不可：**上层告诉你"有没有问题"，下层告诉你"问题在哪"。**

---

## 六类失败归因

拿到 badcase 按决策树走，不要跳步：

| 类型 | 判定 | 该动哪里 | 无效手段 |
|---|---|---|---|
| A. 召回失败 | gold 不在 Top-K | 改写、混合检索、补语料 | rerank |
| B. 上下文不完整 | 命中了但被截断/挤出 | 调 Top-K、父子块、压缩 | 改 Prompt |
| C. 上下文污染 | 干扰项进上下文且模型跟着错 | 重排、去重、metadata 过滤 | 加大 Top-K |
| D. 幻觉 | 断言无上下文支撑 | 引用强制、降温度、结构化输出 | 换更大模型 |
| E. 理解偏差 | 忠于材料但答非所问 | Prompt、few-shot、多轮消解 | 补语料 |
| F. 知识缺失 | 语料里没有答案 | 补语料、更新机制、拒答策略 | 任何检索手段 |

**优化顺序由失败类型占比决定，不由手段高级程度决定。** 70% 是 A 类时先上 rerank，投入会全部打水漂。

---

## 三条实测结论（检索层）

语料 29 篇电商运营知识库，评测集 25 条（含 12 条口语化），K = 10。

| 方案 | Recall@1 | Δ | Recall@5 | MRR@10 |
|---|---|---|---|---|
| A. 纯向量（bge-m3 + pgvector） | **1.000** | — | 1.000 | 1.000 |
| B. + BM25 混合 | 0.960 | **-4.0pt** | 1.000 | 0.973 |
| C. + bge-reranker | 0.960 | +0.0pt | 1.000 | 0.980 |
| D. + query 改写 | 1.000 | +4.0pt | 1.000 | 1.000 |

1. **混合检索成了负资产**——ES 默认分词器把中文切成单字，虚词噪声稀释了向量排序。这是配置问题，不是算法问题。
2. **重排救不了"被挤出候选池"**——正解在第 3，重排后还是第 3；它甚至把另一条从第 1 挤到第 2。
3. **模型变强后瓶颈转移到评测集**——换成 bge-m3，25 条合成数据全部第 1 名，消融失去区分度。于是补了 12 条难例。

难例集 12 条：四方案均 R@1 0.875 / R@3 1.000 / R@5 1.000。

> 0.875 不是失败——3 条多 gold 的 query，Top-1 只能放一条，理论上限就是 `(9 + 3×0.5)/12`。

---

## 数据飞轮

评测最大的敌人不是模型不够强，是**评测集腐化**：会过期、拦不住回归、看不见新问题。

```
线上流量 → 全链路信号采集 → 难例挖掘与归因预分类
    ↑                                    ↓
分层优化 ← 回归门禁 ← 标注入库（四层评测集）
```

关键设计：

- **信号**：用户 2 轮内重述 > 点踩 > 零结果 > 低分（重述最密集、最真实）
- **分层**：Smoke（30 条，秒级）/ Regression（200 条，门禁）/ Hard（50 条，上限）/ Golden（20 条，校准）
- **门禁**：相对基线跌幅超阈值即阻断合并，不用绝对阈值
- **治理**：双人标注 Kappa > 0.8、训练/评测物理隔离、每季度换 20%
- **健康度**：难例挖掘率、标注吞吐、修复周期（目标 ≤ 14 天）

完整设计与成本模型见主文档第 7 章。

---

## 快速开始

**前置**：Docker Desktop、Python 3.11+、SiliconFlow API Key

```powershell
# 1. 起数据库
docker run -d --name rag-pg -p 5433:5432 `
  -e POSTGRES_PASSWORD=ragpass -e POSTGRES_DB=rag pgvector/pgvector:pg16

docker run -d --name rag-es -p 9200:9200 `
  -e discovery.type=single-node -e xpack.security.enabled=false `
  -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" elasticsearch:8.13.4

# 2. 装依赖（不用 elasticsearch 客户端，走 REST）
python -m pip install "psycopg[binary]" numpy -i https://pypi.org/simple

# 3. 配 Key（只从环境变量读，绝不写进代码）
[Environment]::SetEnvironmentVariable('SILICONFLOW_API_KEY','sk-你的key','User')

# 4. 跑评测
cd code
python run_eval.py                 # 25 条基线
python run_eval.py --compare       # A/B/C/D 消融 + 导出 CSV
python run_eval.py --hard          # 12 条难例集
python run_eval.py --qid=Q21       # 只跑一条
python run_eval.py --rebuild       # 文档改了才需要
```

首次运行会建索引（29 篇，约 200 tokens）。之后向量有磁盘缓存，重跑不重复计费。

---

## 文档

| 文档 | 内容 |
|---|---|
| [**企业生产级RAG评测.md**](企业生产级RAG评测.md) | 主文档：四层指标体系、评测集构建、六类归因决策树、全链路优化、**数据飞轮**、生产化清单、组织机制 |
| [README-真实链路版.md](README-真实链路版.md) | 工程细节、环境踩坑、报错排查表 |

---

## 目录结构

```
code/
├── config.py        Key 只从环境变量读
├── sf_client.py     embedding / rerank + 磁盘缓存
├── vector_store.py  pgvector：HNSW + 余弦检索
├── search_store.py  Elasticsearch：mapping / bulk / match
├── rag_core.py      RRF 融合 / query 改写 / HybridRetriever
├── metrics.py       R@K / P@K / HitRate / MRR / nDCG
├── data.py          29 篇语料 + 25 条评测集
├── data_hard.py     12 条难例
└── results/         逐条明细 CSV
```

---

## 现状说明

| 层 | 状态 |
|---|---|
| 检索层 | **已实现并实测**（本仓库代码） |
| 上下文层 | 方案 + 代码骨架（主文档 8.2 节），未落地 |
| 生成层 | 方案 + LLM judge 骨架（主文档 8.2 节），未落地 |
| 数据飞轮 | 设计完成（主文档第 7 章），待工程化 |

这里写清楚边界，是因为**把没做的说成做了，比不做更糟**。

---

## License

MIT
