"""
config.py —— 所有外部依赖的配置集中在这里。

原则：
1. API Key 只从环境变量读，绝不写进代码、绝不提交到 git。
2. 连接串给本地开发默认值，生产环境全部用环境变量覆盖。
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# SiliconFlow（embedding + rerank）
# ---------------------------------------------------------------------------
API_BASE = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
EMBED_DIM = int(os.getenv("RAG_EMBED_DIM", "1024"))
EMBED_BATCH_SIZE = int(os.getenv("RAG_EMBED_BATCH", "16"))

# ---------------------------------------------------------------------------
# PostgreSQL + pgvector（本地 docker 映射到 5433，避免和已有 PG 冲突）
# ---------------------------------------------------------------------------
PG_DSN = os.getenv(
    "RAG_PG_DSN",
    "host=127.0.0.1 port=5433 dbname=rag user=postgres password=ragpass",
)
PG_TABLE = os.getenv("RAG_PG_TABLE", "chunks")

# ---------------------------------------------------------------------------
# Elasticsearch（本地 docker 单节点，关闭安全认证）
# ---------------------------------------------------------------------------
ES_URL = os.getenv("RAG_ES_URL", "http://127.0.0.1:9200")
ES_INDEX = os.getenv("RAG_ES_INDEX", "rag_chunks")


def get_api_key() -> str:
    """读取 SiliconFlow API Key，缺失时给出明确报错而不是静默失败。"""
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "没有找到 SILICONFLOW_API_KEY。\n"
            "PowerShell 临时设置（当前窗口有效）：\n"
            '  $env:SILICONFLOW_API_KEY = "sk-..."\n'
            "永久设置（写入用户环境变量）：\n"
            "  [Environment]::SetEnvironmentVariable('SILICONFLOW_API_KEY','sk-...','User')"
        )
    return key
