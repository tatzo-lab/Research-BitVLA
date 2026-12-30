"""入力のデコード。APIが受け取った画像のバイト列を配列にする。"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def decode_jpeg(data: bytes) -> np.ndarray:
    """JPEGのバイト列をRGB uint8の配列にする。"""
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
