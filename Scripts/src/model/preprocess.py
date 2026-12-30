"""BitVLAの入力の前処理。

BitVLAのLIBEROチェックポイントは、full_image → wrist_imageの順に224x224の
RGB uint8を受け取る。元の観測は256x256なので、ここで視覚エンコーダーの入力解像度に
合わせる。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.schemas.common import VISION_INPUT_SIZE, Observation

#: 縮小に使う補間。OpenVLA系の評価手順に合わせてLanczosを使う
RESAMPLE = Image.Resampling.LANCZOS


def resize_for_vision_encoder(image: np.ndarray, size: int = VISION_INPUT_SIZE) -> np.ndarray:
    """視覚エンコーダーの入力解像度に縮小する。"""
    if image.shape[0] == size and image.shape[1] == size:
        return image
    with Image.fromarray(image) as pil:
        return np.asarray(pil.resize((size, size), RESAMPLE), dtype=np.uint8)


def preprocess_observation(observation: Observation, size: int = VISION_INPUT_SIZE) -> Observation:
    """観測の全画像を視覚エンコーダーの入力解像度にそろえる。"""
    return Observation(
        images={name: resize_for_vision_encoder(image, size) for name, image in observation.images.items()},
        state=np.asarray(observation.state, dtype=np.float32),
        instruction=observation.instruction,
    )
