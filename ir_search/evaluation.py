from math import log2


def precision_at_k(ranked_paper_ids, relevant_paper_ids, k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant = set(relevant_paper_ids)
    retrieved = list(ranked_paper_ids)[:k]
    return sum(paper_id in relevant for paper_id in retrieved) / k


def recall_at_k(ranked_paper_ids, relevant_paper_ids, k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant = set(relevant_paper_ids)
    if not relevant:
        return 0.0
    retrieved = set(list(ranked_paper_ids)[:k])
    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(ranked_paper_ids, relevant_paper_ids) -> float:
    relevant = set(relevant_paper_ids)
    for rank, paper_id in enumerate(ranked_paper_ids, start=1):
        if paper_id in relevant:
            return 1 / rank
    return 0.0


def average_precision(ranked_paper_ids, relevant_paper_ids) -> float:
    """Average precision for one query using binary relevance."""
    relevant = set(relevant_paper_ids)
    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, paper_id in enumerate(ranked_paper_ids, start=1):
        if paper_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def ndcg_at_k(ranked_paper_ids, graded_relevance, k: int = 5) -> float:
    """NDCG@k using graded relevance labels, with unjudged papers at grade 0."""
    if k <= 0:
        raise ValueError("k must be positive.")

    def dcg(grades):
        return sum(
            (2**grade - 1) / log2(rank + 1)
            for rank, grade in enumerate(grades, start=1)
        )

    actual = [graded_relevance.get(paper_id, 0) for paper_id in ranked_paper_ids[:k]]
    ideal = sorted(graded_relevance.values(), reverse=True)[:k]
    ideal_score = dcg(ideal)
    return 0.0 if ideal_score == 0 else dcg(actual) / ideal_score
