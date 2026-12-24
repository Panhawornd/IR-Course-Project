"""Search and snippet helpers used by the command-line interface."""

from __future__ import annotations

from contextlib import closing
from math import log
import re
import sqlite3
import textwrap

from ir_search.corpus import (
    DB_PATH,
    TOKEN_PATTERN,
    document_id_map,
    load_passages,
    tokenize,
)
from ir_search.keyword_search import KeywordIndex
from ir_search.ranking import rank_hybrid
from ir_search.semantic_search import MODEL_NAME, SemanticIndex


def query_focused_snippet(
    text: str,
    query: str,
    max_chars: int = 260,
    term_weights: dict[str, float] | None = None,
) -> tuple[str, bool, float]:
    """Return a short sentence centered on query terms when possible."""
    normalized_text = " ".join(str(text or "").split())
    query_terms = set(tokenize(query))
    if not normalized_text:
        return "", False, 0.0

    weights = term_weights or {}
    sentence_matches = []
    for sentence in re.split(r"(?<=[.!?])\s+", normalized_text):
        sentence_terms = tokenize(sentence)
        has_short_numeric_sentence = len(sentence_terms) < 12 and any(
            character.isdigit() for character in sentence
        )
        if has_short_numeric_sentence:
            continue

        matched_terms = query_terms.intersection(sentence_terms)
        if matched_terms:
            relevance = sum(weights.get(term, 1.0) for term in matched_terms)
            sentence_matches.append(
                (relevance, len(matched_terms), sentence, matched_terms)
            )

    if not sentence_matches:
        return (
            textwrap.shorten(
                normalized_text,
                width=max_chars,
                placeholder="...",
            ),
            False,
            0.0,
        )

    relevance, _, sentence, _ = max(
        sentence_matches,
        key=lambda item: (item[0], item[1]),
    )
    return sentence, True, relevance


class PaperSearch:
    """Load the scraped corpus and run the selected retrieval method."""

    def __init__(self) -> None:
        self.passages = load_passages()
        self.paper_labels = document_id_map(self.passages["paper_id"])
        self.keyword_index = KeywordIndex(self.passages)
        self._semantic_index = None
        self._spellchecker = None
        self._spellchecker_loaded = False

    def _load_spellchecker(self):
        if self._spellchecker_loaded:
            return self._spellchecker
        self._spellchecker_loaded = True

        try:
            from ir_search.spelling import build_spellchecker

            with closing(sqlite3.connect(DB_PATH)) as connection:
                term_rows = connection.execute(
                    "SELECT term, frequency FROM term_frequencies"
                ).fetchall()
        except (ImportError, sqlite3.Error):
            return None

        if term_rows:
            self._spellchecker = build_spellchecker(dict(term_rows))
        return self._spellchecker

    def prepare_query(self, query: str, enabled: bool):
        if not enabled:
            return query, [], True

        spellchecker = self._load_spellchecker()
        if spellchecker is None:
            return query, [], False

        from ir_search.spelling import suggest_query

        suggestions = [
            suggestion
            for suggestion in suggest_query(query, spellchecker)
            if not any(
                mark in str(suggestion["query_word"])
                for mark in ("-", "'")
            )
        ]
        return query, suggestions, True

    @staticmethod
    def apply_query_corrections(query: str, accepted_corrections) -> str:
        """Apply only spelling suggestions selected in the CLI."""
        from ir_search.spelling import apply_accepted_corrections

        return apply_accepted_corrections(query, accepted_corrections)

    def _get_semantic_index(self):
        if self._semantic_index is not None:
            return self._semantic_index

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Semantic search needs sentence-transformers. Install the project "
                "requirements in the active Python environment."
            ) from exc

        model = SentenceTransformer(MODEL_NAME)
        self._semantic_index = SemanticIndex(self.passages, model, MODEL_NAME)
        return self._semantic_index

    def search(self, query: str, method: str, top_k: int):
        if method == "tfidf":
            return self.keyword_index.rank_tfidf(query, top_k=top_k)
        if method == "bm25":
            return self.keyword_index.rank_bm25(query, top_k=top_k)
        if method == "semantic":
            return self._get_semantic_index().rank(query, top_k=top_k)
        if method == "hybrid":
            semantic_index = self._get_semantic_index()
            return rank_hybrid(
                self.passages,
                self.keyword_index.bm25_scores(query),
                semantic_index.scores(query),
                top_k=top_k,
            )
        raise ValueError(f"Unknown search method: {method}")

    def query_term_weights(self, query: str) -> dict[str, float]:
        passage_count = self.keyword_index.passage_count
        weights = {}
        for term in set(tokenize(query)):
            document_frequency = len(self.keyword_index.inverted_index.get(term, ()))
            weights[term] = log(
                1
                + (passage_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
        return weights

    def snippets_for_results(
        self,
        results,
        query: str,
        term_weights: dict[str, float],
        max_chars: int,
    ) -> dict[int, tuple[str, bool]]:
        snippets = {}
        for paper_id in results["paper_id"].astype(int):
            paper_passages = self.passages.loc[
                self.passages["paper_id"] == paper_id,
                "text",
            ]
            candidates = [
                query_focused_snippet(
                    passage_text,
                    query,
                    max_chars=max_chars,
                    term_weights=term_weights,
                )
                for passage_text in paper_passages
            ]
            snippet, has_match, _ = max(
                candidates,
                key=lambda candidate: (candidate[1], candidate[2]),
            )
            snippets[paper_id] = (snippet, has_match)
        return snippets
