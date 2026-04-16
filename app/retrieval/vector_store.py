import faiss
import pickle
import numpy as np
from pathlib import Path
from typing import BinaryIO, cast

from app.schemas.documents import ChunkRecord, RetrievedChunk


class FaissVectorStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.index_path = self.index_dir / "chunks.index"
        self.metadata_path = self.index_dir / "chunks.pkl"
        self.index: faiss.Index | None = None
        self.chunk_records: list[ChunkRecord] = []
        self.embedding_dim: int | None = None
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def build(self, chunk_records: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        if not chunk_records:
            raise ValueError("Cannot build vector store with no chunk records.")
        if len(chunk_records) != len(embeddings):
            raise ValueError("Chunk record count must match embedding count.")
        
        vectors = np.array(embeddings, dtype=np.float32)
        index = faiss.IndexFlatL2(self.embedding_dim)
        index.add(vectors)  # type: ignore[call-arg]
        self.index = index
        self.chunk_records = chunk_records

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        if self.index is None:
            raise ValueError("Vector store is not initialized.")
        if self.embedding_dim is None:
            raise ValueError("Embedding dimension is not initialized.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_vector = np.array([query_embedding], dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape[1] != self.embedding_dim:
            raise ValueError("Query embedding dimension does not match FAISS index dimension.")
            
        distances, indices = self.index.search(query_vector, top_k)  # type: ignore[call-arg]
        results: list[RetrievedChunk] = []
        for rank, (distance, index_position) in enumerate(zip(distances[0].tolist(), indices[0].tolist()), start=1):
            if index_position < 0:
                continue

            chunk = self.chunk_records[index_position]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=float(distance),
                    rank=rank,
                    metadata=chunk.metadata
                )
            )

        return results

    def save(self) -> None:
        if self.index is None:
            raise ValueError("Cannot save an empty vector store.")

        faiss.write_index(self.index, str(self.index_path))
        with self.metadata_path.open("wb") as file:
            pickle.dump(
                {
                    "chunk_records": self.chunk_records,
                    "embedding_dim": self.embedding_dim
                },
                file  # type: ignore[arg-type]
            )

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {self.index_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"FAISS metadata file not found: {self.metadata_path}")

        self.index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open("rb") as file:
            payload = pickle.load(cast(BinaryIO, file))

        self.chunk_records = payload["chunk_records"]
        self.embedding_dim = payload["embedding_dim"]

    def is_ready(self) -> bool:
        return self.index is not None and bool(self.chunk_records)
    