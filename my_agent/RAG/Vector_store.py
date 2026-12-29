"""Vector store on Neon Postgres (pgvector). Every row belongs to one user."""
import json
import re

from sqlalchemy import text

from database import engine


class VectorDB:
    table = "rag_chunks"

    def __init__(self):
        self._ready = False

    def _initialize_store(self, dim: int):
        """Create the table on first use; the vector size comes from your embedder."""
        if self._ready:
            return
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id BIGSERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL,
                    embedding vector({int(dim)}) NOT NULL
                )"""))
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS ix_rag_user ON {self.table} (user_id, source)"))
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS ix_rag_fts ON {self.table} "
                "USING gin (to_tsvector('english', content))"))
        self._ready = True

    def store_data(self, docs, embeds, user_id: int):
        if embeds is None or len(docs) != len(embeds) or not docs:
            raise ValueError("Documents and embeddings are missing or don't match.")

        rows = []
        for idx, (doc, emb) in enumerate(zip(docs, embeds)):
            meta = dict(doc.metadata)
            source = re.split(r"[\\/]", str(meta.get("Source", "unknown")))[-1]
            meta.update(Source=source, dict_index=idx)
            meta.pop("source", None)                      # hides the server path
            rows.append({"u": user_id, "s": source,
                         "c": doc.page_content.replace("\x00", ""),
                         "m": json.dumps(meta, default=str),
                         "e": str(emb.tolist())})

        self._initialize_store(len(embeds[0]))
        with engine.begin() as conn:                      # one transaction
            # same user re-uploading a file name replaces the old chunks
            for source in {r["s"] for r in rows}:
                conn.execute(text(f"DELETE FROM {self.table} WHERE user_id=:u AND source=:s"),
                             {"u": user_id, "s": source})
            conn.execute(text(f"""
                INSERT INTO {self.table} (user_id, source, content, metadata, embedding)
                VALUES (:u, :s, :c, CAST(:m AS jsonb), CAST(:e AS vector))"""), rows)

    def dense_search(self, query_embedding, user_id: int, k: int = 20):
        self._initialize_store(len(query_embedding))
        sql = text(f"""
            SELECT id, content, metadata,
                   1 - (embedding <=> CAST(:q AS vector)) AS score
            FROM {self.table}
            WHERE user_id = :u
            ORDER BY embedding <=> CAST(:q AS vector)
            LIMIT :k""")
        with engine.connect() as conn:
            return conn.execute(sql, {"q": str(query_embedding.tolist()),
                                      "u": user_id, "k": k}).mappings().all()

    def keyword_search(self, query: str, user_id: int, k: int = 20):
        words = re.findall(r"\w+", query.lower())
        if not words:
            return []
        sql = text(f"""
            SELECT id, content, metadata,
                   ts_rank_cd(to_tsvector('english', content), q) AS score
            FROM {self.table}, to_tsquery('english', :q) AS q
            WHERE user_id = :u AND to_tsvector('english', content) @@ q
            ORDER BY score DESC
            LIMIT :k""")
        with engine.connect() as conn:
            return conn.execute(sql, {"q": " | ".join(words), "u": user_id, "k": k}).mappings().all()