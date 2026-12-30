"""画像とバイト列の相互変換。"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def array_to_png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def png_bytes_to_array(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def array_to_png_b64(image: np.ndarray) -> str:
    return base64.b64encode(array_to_png_bytes(image)).decode("ascii")


def png_b64_to_array(encoded: str) -> np.ndarray:
    return png_bytes_to_array(base64.b64decode(encoded))


def png_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return int(image.width), int(image.height)
