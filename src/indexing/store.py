"""PostgreSQL + pgvector store for the chunks.

One row per chunk: the filter columns, the content, every chunk field in
`metadata` (jsonb), the bge-m3 dense vector, and bge-m3's learned sparse
weights (kept for the alternative sparse configuration).

Search is exact cosine distance with no approximate (HNSW) index: 1,897
vectors scan in milliseconds, and an approximate index can drop rows once a
jurisdiction filter applies. Equal distances are broken by chunk_id, so
results are deterministic. The jurisdiction filter runs inside the SQL
query, as CLAUDE.md requires.

Statute and Industrial Court award chunks share the table (milestone A2).
`doc_type` keeps them apart: an award has the IRA's jurisdiction
("Malaysia"), so the jurisdiction filter alone would let awards into the
statute lane. A search returns statutes unless it asks for awards.
"""

from __future__ import annotations

import os
from typing import Sequence

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

_FILTER_COLUMNS = ("doc_id", "jurisdiction", "statute", "section", "chunk_type", "status", "citation")
DOC_TYPES = ("statute", "award")


def doc_type(chunk: dict) -> str:
    """"award" for an Industrial Court award chunk, "statute" for every statute chunk.

    Statute chunks have no doc_type field; the registry's principal / subsidiary
    distinction stays in config and does not matter for the lanes.
    """
    return "award" if chunk.get("doc_type") == "award" else "statute"


def connect(config: dict) -> psycopg.Connection:
    """Open a connection to the local index database (password from .env).

    DB_HOST / DB_PORT override the config, so the same code connects from
    the host (127.0.0.1) and from the ML container (the "db" service).
    """
    load_dotenv()
    db = config["database"]
    conn = psycopg.connect(
        host=os.environ.get("DB_HOST", db["host"]), port=int(os.environ.get("DB_PORT", db["port"])),
        dbname=db["name"], user=db["user"],
        password=os.environ[db["password_env"]], connect_timeout=3,
    )
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def chunk_row(chunk: dict, embedding: Sequence[float], sparse: dict, index_version: str) -> dict:
    """The table row for one chunk."""
    row = {column: chunk.get(column) for column in _FILTER_COLUMNS}
    row.update(
        doc_type=doc_type(chunk),
        chunk_id=chunk["chunk_id"],
        content=chunk["content"],
        metadata=chunk,
        embedding=[float(x) for x in embedding],
        sparse={str(k): float(v) for k, v in sparse.items()},
        index_version=index_version,
    )
    return row


class ChunkStore:
    def __init__(self, conn: psycopg.Connection, dim: int, table: str = "chunks"):
        self.conn, self.dim, self.table = conn, dim, table

    def ensure_schema(self) -> None:
        t = self.table
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {t} (
                chunk_id      text PRIMARY KEY,
                doc_id        text NOT NULL,
                jurisdiction  text NOT NULL,
                statute       text NOT NULL,
                section       text,
                chunk_type    text NOT NULL,
                status        text NOT NULL,
                citation      text NOT NULL,
                content       text NOT NULL,
                metadata      jsonb NOT NULL,
                embedding     vector({self.dim}) NOT NULL,
                sparse        jsonb,
                index_version text NOT NULL,
                doc_type      text NOT NULL DEFAULT 'statute'
            )"""
        )
        # A table built before awards (M2 to M6) gets the column; its rows are all statutes.
        self.conn.execute(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS doc_type text NOT NULL DEFAULT 'statute'")
        for column in ("jurisdiction", "doc_id", "status", "index_version", "doc_type"):
            self.conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_{column} ON {t} ({column})")
        self.conn.commit()

    def upsert(self, rows: list[dict]) -> None:
        columns = (*_FILTER_COLUMNS, "doc_type", "chunk_id", "content", "metadata", "embedding", "sparse",
                   "index_version")
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c != "chunk_id")
        sql = (
            f"INSERT INTO {self.table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(['%s'] * len(columns))}) "
            f"ON CONFLICT (chunk_id) DO UPDATE SET {updates}"
        )
        values = [
            tuple(Jsonb(row[c]) if c in ("metadata", "sparse") else row[c] for c in columns)
            for row in rows
        ]
        with self.conn.cursor() as cursor:
            cursor.executemany(sql, values)
        self.conn.commit()

    def delete_other_versions(self, index_version: str) -> int:
        cursor = self.conn.execute(f"DELETE FROM {self.table} WHERE index_version <> %s", (index_version,))
        self.conn.commit()
        return cursor.rowcount

    def count(self, index_version: str) -> int:
        return self.conn.execute(
            f"SELECT count(*) FROM {self.table} WHERE index_version = %s", (index_version,)
        ).fetchone()[0]

    def stored_vectors(self, chunk_ids: list[str]) -> dict[str, tuple[str, list[float], dict]]:
        """chunk_id -> (content, dense vector, sparse weights) of the rows that exist.

        The build reuses a stored vector when the chunk's content is unchanged, so
        adding awards does not re-embed the statutes (plan A2, P2).
        """
        if not chunk_ids:
            return {}
        rows = self.conn.execute(
            f"SELECT chunk_id, content, embedding, sparse FROM {self.table} WHERE chunk_id = ANY(%s)",
            (list(chunk_ids),),
        ).fetchall()
        return {chunk_id: (content, [float(x) for x in embedding.to_list()], sparse or {})
                for chunk_id, content, embedding, sparse in rows}

    def dense_search(
        self,
        vector: Sequence[float],
        k: int = 20,
        jurisdictions: list[str] | None = None,
        index_version: str | None = None,
        exclude_parse_rules: list[str] | None = None,
        doc_type: str = "statute",
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Top k (chunk_id, cosine similarity), filtered in SQL.

        `doc_type` is "statute" unless the caller asks for awards, so every
        statute search (pipeline, smoke, scripts) stays statute-only. `doc_ids`
        limits the search to those documents (the award lane's region rule).

        `exclude_parse_rules` leaves out chunks made by those parser rules.
        Used for the "(Omitted)." / "(Deleted by ...)" placeholders: their
        near-empty content is a little similar to every query, so nonsense
        queries land on them. BM25 still finds them by section number.
        """
        import numpy as np

        if doc_type not in DOC_TYPES:
            raise ValueError(f"unknown doc_type {doc_type!r}; expected one of {DOC_TYPES}")
        query_vector = np.asarray(vector, dtype=np.float32)
        conditions, params = ["doc_type = %s"], [doc_type]
        if jurisdictions is not None:
            conditions.append("jurisdiction = ANY(%s)")
            params.append(list(jurisdictions))
        if index_version is not None:
            conditions.append("index_version = %s")
            params.append(index_version)
        if exclude_parse_rules:
            conditions.append("NOT (coalesce(metadata->>'parse_rule', '') = ANY(%s))")
            params.append(list(exclude_parse_rules))
        if doc_ids is not None:
            conditions.append("doc_id = ANY(%s)")
            params.append(list(doc_ids))
        where = f"WHERE {' AND '.join(conditions)}"
        rows = self.conn.execute(
            f"SELECT chunk_id, 1 - (embedding <=> %s) AS score FROM {self.table} {where} "
            "ORDER BY embedding <=> %s, chunk_id LIMIT %s",
            (query_vector, *params, query_vector, k),
        ).fetchall()
        return [(chunk_id, float(score)) for chunk_id, score in rows]

    def similarities(
        self, vector: Sequence[float], chunk_ids: list[str], index_version: str | None = None
    ) -> dict[str, float]:
        """Cosine similarity of the query to each named chunk (any that exist)."""
        import numpy as np

        if not chunk_ids:
            return {}
        sql = f"SELECT chunk_id, 1 - (embedding <=> %s) FROM {self.table} WHERE chunk_id = ANY(%s)"
        params: list = [np.asarray(vector, dtype=np.float32), list(chunk_ids)]
        if index_version is not None:
            sql += " AND index_version = %s"
            params.append(index_version)
        return {chunk_id: float(score) for chunk_id, score in self.conn.execute(sql, params).fetchall()}
