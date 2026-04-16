import typer
from rich import print

from app.config import get_settings
from app.ingestion.ingest_pipeline import IngestPipeline
from app.retrieval.retriever import Retriever


app = typer.Typer(help="Ingest JSON data folders and build the FAISS index.")


@app.command()
def main(
    folders: str = typer.Option(
        "clean",
        "--folders",
        help="Comma-separated dataset folders such as clean or clean,conflicting",
    ),
) -> None:
    settings = get_settings()
    folder_names = [item.strip() for item in folders.split(",") if item.strip()]

    ingest_pipeline = IngestPipeline(data_dir=settings.DATA_DIR)
    ingestion_result = ingest_pipeline.run(folder_names=folder_names)

    retriever = Retriever(settings=settings)
    retriever.index_chunks(ingestion_result.chunk_records)

    print(
        {
            "status": "ok",
            "corpus_folders": ingestion_result.corpus_folders,
            "chunk_count": ingestion_result.chunk_count,
            "document_count": ingestion_result.document_count,
            "faiss_index_dir": str(settings.FAISS_INDEX_DIR),
        }
    )


if __name__ == "__main__":
    app()
    