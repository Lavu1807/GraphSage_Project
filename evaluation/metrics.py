import math


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Calculates Precision@K for retrieval results."""
    if not retrieved or k <= 0:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Calculates Recall@K for retrieval results."""
    if not relevant or k <= 0:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / len(relevant)


def mrr(retrieved: list[str], relevant: list[str]) -> float:
    """Calculates Mean Reciprocal Rank."""
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Calculates Normalized Discounted Cumulative Gain at K."""
    if not retrieved or not relevant or k <= 0:
        return 0.0

    retrieved_k = retrieved[:k]

    dcg = 0.0
    for i, doc in enumerate(retrieved_k):
        if doc in relevant:
            dcg += 1.0 / math.log2(i + 2)  # i=0 -> log2(2)=1

    idcg = 0.0
    for i in range(min(len(relevant), k)):
        idcg += 1.0 / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg
