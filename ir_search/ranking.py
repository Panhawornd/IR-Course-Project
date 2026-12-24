import numpy as np
import pandas as pd


RESULT_COLUMNS = [
    "paper_id",
    "title",
    "authors",
    "publication_year",
    "source_url",
    "pdf_url",
    "passage_no",
    "text",
    "score",
]


def rank_papers(
    passages: pd.DataFrame,
    scores: pd.Series | np.ndarray,
    top_k: int = 5,
    *,
    positive_only: bool = True,
) -> pd.DataFrame:
    if top_k < 0:
        raise ValueError("top_k must not be negative.")

    scores = scores_in_passage_order(passages, scores)
    if len(scores) != len(passages):
        raise ValueError("There must be one score for each passage.")

    ranked = passages.reset_index(drop=True).assign(score=scores)
    if positive_only:
        ranked = ranked.loc[ranked["score"] > 0]
    ranked = ranked.sort_values("score", ascending=False, kind="stable")
    return (
        ranked.drop_duplicates("paper_id")
        .head(top_k)
        .loc[:, RESULT_COLUMNS]
        .reset_index(drop=True)
    )


def scores_in_passage_order(
    passages: pd.DataFrame, scores: pd.Series | np.ndarray
) -> np.ndarray:
    if isinstance(scores, pd.Series):
        passage_ids = passages["passage_id"].to_numpy()
        if not scores.index.is_unique or set(scores.index) != set(passage_ids):
            raise ValueError("Scores must cover each passage_id exactly once.")
        scores = scores.reindex(passage_ids).to_numpy(dtype=float)

    return np.asarray(scores, dtype=float).reshape(-1)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores

    score_range = scores.max() - scores.min()
    if score_range == 0:
        return np.zeros_like(scores)

    return (scores - scores.min()) / score_range


def rank_hybrid(
    passages: pd.DataFrame,
    bm25_scores: pd.Series | np.ndarray,
    semantic_scores: pd.Series | np.ndarray,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    top_k: int = 5,
) -> pd.DataFrame:
    if alpha < 0 or beta < 0 or not np.isclose(alpha + beta, 1.0):
        raise ValueError("alpha and beta must be non-negative and sum to 1.")

    bm25_scores = scores_in_passage_order(passages, bm25_scores)
    semantic_scores = scores_in_passage_order(passages, semantic_scores)
    if len(bm25_scores) != len(semantic_scores):
        raise ValueError("BM25 and semantic scores must cover the same passages.")

    combined_scores = (
        alpha * normalize_scores(bm25_scores)
        + beta * normalize_scores(semantic_scores)
    )
    return rank_papers(passages, combined_scores, top_k, positive_only=False)
