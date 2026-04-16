from app.schemas.documents import ChunkRecord


def chunk_matches_metadata_filters(
    chunk: ChunkRecord,
    metadata_filters: dict[str, object],
) -> bool:
    if not metadata_filters:
        return True

    extra = chunk.metadata.extra

    for key, expected_value in metadata_filters.items():
        actual_value = extra.get(key)

        if isinstance(expected_value, list):
            if isinstance(actual_value, list):
                if not any(item in actual_value for item in expected_value):
                    return False
            else:
                if actual_value not in expected_value:
                    return False
            continue

        if isinstance(actual_value, list):
            if expected_value not in actual_value:
                return False
            continue

        if actual_value != expected_value:
            return False

    return True


def filter_chunks(
    chunks: list[ChunkRecord],
    metadata_filters: dict[str, object],
) -> list[ChunkRecord]:
    return [
        chunk
        for chunk in chunks
        if chunk_matches_metadata_filters(chunk, metadata_filters)
    ]
