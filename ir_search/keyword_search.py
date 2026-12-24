from collections import Counter, defaultdict
from math import log

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import tokenize
from .ranking import rank_papers


class KeywordIndex:
    def __init__(self, passages: pd.DataFrame) -> None:
        self.passages = passages.reset_index(drop=True)
        self.tokenized_passages = [
            tokenize(text) for text in self.passages["text"]
        ]
        self.passage_count = len(self.passages)

        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            norm="l2",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.passages["text"])

        self.inverted_index = defaultdict(list)
        self.passage_lengths = []
        for passage_row, tokens in enumerate(self.tokenized_passages):
            term_counts = Counter(tokens)
            self.passage_lengths.append(len(tokens))
            for term, term_frequency in term_counts.items():
                self.inverted_index[term].append((passage_row, term_frequency))

        self.average_passage_length = (
            sum(self.passage_lengths) / self.passage_count
        )

    def tfidf_scores(self, query: str) -> pd.Series:
        query_vector = self.vectorizer.transform([query])
        scores = (self.tfidf_matrix @ query_vector.T).toarray().ravel()
        return pd.Series(
            scores, index=self.passages["passage_id"], name="tfidf_score"
        )

    def bm25_scores(
        self, query: str, k1: float = 1.5, b: float = 0.75
    ) -> pd.Series:
        scores = np.zeros(self.passage_count, dtype=float)

        for term in set(tokenize(query)):
            postings = self.inverted_index.get(term, ())
            document_frequency = len(postings)
            if not document_frequency:
                continue

            inverse_document_frequency = log(
                1
                + (self.passage_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )

            for passage_row, term_frequency in postings:
                length_normalization = k1 * (
                    1
                    - b
                    + b
                    * self.passage_lengths[passage_row]
                    / self.average_passage_length
                )
                scores[passage_row] += (
                    inverse_document_frequency
                    * term_frequency
                    * (k1 + 1)
                    / (term_frequency + length_normalization)
                )

        return pd.Series(
            scores, index=self.passages["passage_id"], name="bm25_score"
        )

    def rank_tfidf(self, query: str, top_k: int = 5) -> pd.DataFrame:
        return rank_papers(self.passages, self.tfidf_scores(query), top_k)

    def rank_bm25(
        self,
        query: str,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> pd.DataFrame:
        return rank_papers(self.passages, self.bm25_scores(query, k1, b), top_k)
