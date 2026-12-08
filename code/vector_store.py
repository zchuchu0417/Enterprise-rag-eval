"""
vector_store.py —— PostgreSQL + pgvector 向量库封装。

为什么用 pgvector 而不是 FAISS：
  · 数据不离开数据库，能和业务表 join、能做权限过滤、能事务回滚
  · 不需要额外维护一个向量服务
  · 数据量到千万级之前，HNSW 索引足够用
FAISS 适合离线、只读、超大规模的检索；线上业务系统通常选 pgvector / Milvus。
"""

from __future__ import annotations

import psycopg
from psycopg import sql

from config import EMBED_DIM, PG_DSN, PG_TABLE


def _to_vector_literal(vec: list[float]) -> str:
    """pgvector 接受 '[0.1,0.2,...]' 这样的字符串字面量。"""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


class PgVectorStore:
    def __init__(self, dsn: str = PG_DSN, table: str = PG_TABLE, dim: int = EMBED_DIM):
        self.dsn = dsn
        self.table = table
        self.dim = dim

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn)

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {} (
                        id        text PRIMARY KEY,
                        content   text NOT NULL,
                        embedding vector({}) NOT NULL
                    )
                    """
                ).format(sql.Identifier(self.table), sql.Literal(self.dim))
            )

    def reset(self) -> None:
        with self._connect() as conn:
            conn.execute(
                sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(self.table))
            )
        self.ensure_schema()

    def upsert(
        self,
        ids: list[str],
        texts: list[str],
        vectors: list[list[float]],
    ) -> None:
        if not (len(ids) == len(texts) == len(vectors)):
            raise ValueError("ids / texts / vectors 长度必须一致")
        rows = [
            (doc_id, text, _to_vector_literal(vec))
            for doc_id, text, vec in zip(ids, texts, vectors)
        ]
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    sql.SQL(
                        """
                        INSERT INTO {} (id, content, embedding)
                        VALUES (%s, %s, CAST(%s AS vector))
                        ON CONFLICT (id) DO UPDATE
                        SET content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding
                        """
                    ).format(sql.Identifier(self.table)),
                    rows,
                )

    def build_index(self) -> None:
        """建 HNSW 索引。数据量小时用不上，但生产必须有。"""
        index_name = f"{self.table}_embedding_hnsw"
        with self._connect() as conn:
            conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON {} "
                    "USING hnsw (embedding vector_cosine_ops)"
                ).format(sql.Identifier(index_name), sql.Identifier(self.table))
            )

    def search(self, vector: list[float], top_k: int = 20) -> list[tuple[str, float]]:
        literal = _to_vector_literal(vector)
        with self._connect() as conn:
            cur = conn.execute(
                sql.SQL(
                    """
                    SELECT id, 1 - (embedding <=> CAST(%s AS vector)) AS score
                    FROM {}
                    ORDER BY embedding <=> CAST(%s AS vector)
                    LIMIT %s
                    """
                ).format(sql.Identifier(self.table)),
                (literal, literal, top_k),
            )
            return [(row[0], float(row[1])) for row in cur.fetchall()]

    def count(self) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(self.table))
            )
            return int(cur.fetchone()[0])
