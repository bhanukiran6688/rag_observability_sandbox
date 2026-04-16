


def recall_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
) -> float:
    relevant_set = set(relevant_chunk_ids)
    if not relevant_set:
        return 0.0

    retrieved_set = set(retrieved_chunk_ids)
    hits = len(retrieved_set.intersection(relevant_set))
    return hits / len(relevant_set)


def precision_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
) -> float:
    if not retrieved_chunk_ids:
        return 0.0

    relevant_set = set(relevant_chunk_ids)
    hits = sum(1 for chunk_id in retrieved_chunk_ids if chunk_id in relevant_set)
    return hits / len(retrieved_chunk_ids)


def mean_reciprocal_rank(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
) -> float:
    relevant_set = set(relevant_chunk_ids)
    if not relevant_set:
        return 0.0

    for index, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / index

    return 0.0


def context_coverage(
    selected_context_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
) -> float:
    relevant_set = set(relevant_chunk_ids)
    if not relevant_set:
        return 0.0

    selected_set = set(selected_context_chunk_ids)
    hits = len(selected_set.intersection(relevant_set))
    return hits / len(relevant_set)
