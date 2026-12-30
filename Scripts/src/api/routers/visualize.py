"""POST /visualize：reporting層。行動チャンクの図を返す。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from src.reporting.encode import png_size
from src.reporting.figures import save_action_chunk_figure
from src.schemas.contract import VisualizeRequest

router = APIRouter()


@router.post("/visualize")
def visualize(request: VisualizeRequest) -> Response:
    actions = np.asarray(request.actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise HTTPException(status_code=422, detail="actions は (チャンク長, 7) の形")
    reference = None
    if request.reference is not None:
        reference = np.asarray(request.reference, dtype=np.float32)
        if reference.shape != actions.shape:
            raise HTTPException(status_code=422, detail="reference の形が actions と違う")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "chunk.png"
        save_action_chunk_figure(actions, path, reference=reference, title=request.title)
        payload = path.read_bytes()
    width, height = png_size(payload)
    return Response(
        content=payload,
        media_type="image/png",
        headers={"X-Width": str(width), "X-Height": str(height)},
    )
