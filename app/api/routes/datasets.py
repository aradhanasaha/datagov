"""GET /v1/datasets?q= - search the catalog directly.

No model is involved, so this endpoint costs nothing and is the honest way to
see what retrieval alone does with a phrase. Useful for debugging a bad answer:
if the right dataset is not here, the planner never had a chance.
"""

from fastapi import APIRouter, Query

from app.api.schemas import DatasetOut, DatasetSearchResponse
from app.orchestrator.service import search_terms
from app.search.service import search
from app.search.types import SearchRequest

router = APIRouter(prefix="/v1", tags=["datasets"])


@router.get("/datasets", response_model=DatasetSearchResponse)
async def search_datasets(
    q: str = Query(min_length=1, max_length=1_000),
    limit: int = Query(default=10, ge=1, le=50),
    state: str | None = Query(default=None, description="rank state-specific datasets higher"),
) -> DatasetSearchResponse:
    result = await search(
        SearchRequest(topic_terms=search_terms(q), prefer_state=state, limit=limit)
    )
    return DatasetSearchResponse(
        query=q,
        terms_used=result.terms_used,
        terms_dropped=result.terms_dropped,
        total_matches=result.total_matches,
        exact=result.is_exact,
        datasets=[
            DatasetOut(
                resource_id=c.resource_id,
                title=c.title,
                org=c.org,
                sector=c.sector,
                coverage=str(c.coverage) if c.coverage else None,
                score=round(c.score, 3),
            )
            for c in result.candidates
        ],
    )
