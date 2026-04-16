

from fastapi import APIRouter, Depends

from app.api.deps import get_rag_pipeline
from app.rag.pipeline import RagPipeline
from app.schemas.query import QueryRequest, QueryResponse

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
def run_query(
    request: QueryRequest,
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> QueryResponse:
    return pipeline.run(request)
