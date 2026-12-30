"""GET /health"""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.api.deps import find_runtime
from src.schemas.contract import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    runtime = find_runtime(request.app)
    if runtime is None:
        return HealthResponse(status="unavailable", dataset_name="-", weight_bytes={}, threads=0)
    return HealthResponse(
        status="ok",
        dataset_name=runtime.dataset_name,
        weight_bytes=runtime.weight_bytes,
        threads=runtime.params.threads,
    )
