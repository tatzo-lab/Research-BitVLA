"""POST /infer：model/pipeline層。観測から行動チャンクを返す。"""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from src.api.deps import find_runtime
from src.evaluation.metrics import map_gripper_to_sim
from src.reporting.encode import png_b64_to_array
from src.schemas.common import IMAGE_ORDER, STATE_DIM, Observation, as_float_list
from src.schemas.contract import InferRequest, InferResponse

router = APIRouter()


@router.post("/infer", response_model=InferResponse)
def infer(request: Request, body: InferRequest) -> InferResponse:
    if len(body.state) != STATE_DIM:
        raise HTTPException(status_code=422, detail=f"state は {STATE_DIM} 次元")
    try:
        images = {IMAGE_ORDER[0]: png_b64_to_array(body.full_image_png_b64)}
        if body.wrist_image_png_b64:
            images[IMAGE_ORDER[1]] = png_b64_to_array(body.wrist_image_png_b64)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"画像を読めない: {error}") from error

    runtime = find_runtime(request.app)
    if runtime is None:
        raise HTTPException(status_code=503, detail="推論器が用意されていない")

    observation = Observation(
        images=images,
        state=np.asarray(body.state, dtype=np.float32),
        instruction=body.instruction,
    )
    started = time.perf_counter()
    chunk = runtime.predictor.predict(observation, num_images=body.num_images())
    latency_ms = (time.perf_counter() - started) * 1000.0
    mapped = map_gripper_to_sim(chunk.actions)
    return InferResponse(
        actions=[as_float_list(row) for row in chunk.actions],
        gripper_mapped=as_float_list(mapped[:, -1]),
        chunk_size=chunk.chunk_size,
        action_dim=chunk.action_dim,
        stage_ms={k: float(v) for k, v in chunk.timings_ms.items()},
        latency_ms=latency_ms,
    )
