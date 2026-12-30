"""POST /preprocess：model/preprocess層。視覚エンコーダーの入力を作る。"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.model.preprocess import resize_for_vision_encoder
from src.reporting.encode import array_to_png_bytes, png_bytes_to_array
from src.dataset.loader import decode_jpeg
from src.schemas.common import VISION_INPUT_SIZE

router = APIRouter()


@router.post("/preprocess")
async def preprocess(image: UploadFile = File(...)) -> Response:
    """画像を視覚エンコーダーの入力解像度（224x224）にして返す。"""
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=422, detail="画像が空")
    try:
        array = decode_jpeg(raw) if raw[:2] == b"\xff\xd8" else png_bytes_to_array(raw)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"画像を読めない: {error}") from error
    resized = resize_for_vision_encoder(array, VISION_INPUT_SIZE)
    payload = array_to_png_bytes(resized)
    return Response(
        content=payload,
        media_type="image/png",
        headers={"X-Width": str(resized.shape[1]), "X-Height": str(resized.shape[0])},
    )
