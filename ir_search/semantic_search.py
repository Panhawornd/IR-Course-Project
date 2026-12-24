from contextlib import closing
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import DB_PATH
from .ranking import rank_papers


MODEL_NAME = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"


class SemanticIndex:
    def __init__(
        self,
        passages: pd.DataFrame,
        model,
        model_name: str = MODEL_NAME,
        db_path: Path = DB_PATH,
    ) -> None:
        self.passages = passages.reset_index(drop=True)
        self.model = model
        self.model_name = model_name
        self.db_path = Path(db_path)
        self.embeddings = self._load_or_encode_passages()

    def _load_or_encode_passages(self) -> np.ndarray:
        passage_ids = [int(value) for value in self.passages["passage_id"]]
        text_hashes = {
            int(row.passage_id): hashlib.sha256(row.text.encode("utf-8")).hexdigest()
            for row in self.passages.itertuples()
        }

        with closing(sqlite3.connect(self.db_path)) as connection:
            cached_rows = connection.execute(
                """
                SELECT passage_id, dimensions, vector, text_hash
                FROM passage_embeddings
                WHERE model_name = ?
                """,
                (self.model_name,),
            ).fetchall()

        cached_embeddings = {}
        for passage_id, dimensions, vector, text_hash in cached_rows:
            passage_id = int(passage_id)
            if passage_id not in text_hashes or text_hash != text_hashes[passage_id]:
                continue
            if len(vector) != dimensions * np.dtype(np.float32).itemsize:
                continue

            embedding = np.frombuffer(vector, dtype=np.float32)
            if embedding.size == dimensions:
                cached_embeddings[passage_id] = embedding

        if len(cached_embeddings) == len(passage_ids):
            return np.vstack(
                [cached_embeddings[passage_id] for passage_id in passage_ids]
            )

        embeddings = np.asarray(
            self.model.encode_document(
                self.passages["text"].tolist(),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
        if embeddings.ndim != 2 or embeddings.shape[0] != len(passage_ids):
            raise ValueError("The model must return one vector for each passage.")

        records = [
            (
                passage_id,
                self.model_name,
                embeddings.shape[1],
                embeddings[row].tobytes(),
                text_hashes[passage_id],
            )
            for row, passage_id in enumerate(passage_ids)
        ]
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO passage_embeddings (
                        passage_id, model_name, dimensions, vector, text_hash
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    records,
                )

        return embeddings

    def scores(self, query: str) -> pd.Series:
        query_embedding = np.asarray(
            self.model.encode_query(
                query,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        ).reshape(-1)
        return pd.Series(
            self.embeddings @ query_embedding,
            index=self.passages["passage_id"],
            name="semantic_score",
        )

    def rank(self, query: str, top_k: int = 5) -> pd.DataFrame:
        return rank_papers(
            self.passages, self.scores(query), top_k, positive_only=False
        )
