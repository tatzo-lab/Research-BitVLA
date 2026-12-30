"""POST /normalize：dataset層。画像を観測の正規形にそろえる。"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.reporting.encode import array_to_png_bytes, png_bytes_to_array
from src.dataset.loader import decode_jpeg

router = APIRouter()

#: LIBEROの観測の正規形
OBSERVATION_SIZE = 256


@router.post("/normalize")
async def normalize(image: UploadFile = File(...)) -> Response:
    """任意形式の画像をRGB uint8の256x256 PNGにして返す。"""
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=422, detail="画像が空")
    try:
        array = decode_jpeg(raw) if raw[:2] == b"\xff\xd8" else png_bytes_to_array(raw)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"画像を読めない: {error}") from error
    from src.model.preprocess import resize_for_vision_encoder

    canonical = resize_for_vision_encoder(array, OBSERVATION_SIZE)
    payload = array_to_png_bytes(canonical)
    return Response(
        content=payload,
        media_type="image/png",
        headers={"X-Width": str(canonical.shape[1]), "X-Height": str(canonical.shape[0])},
    )
