"""全層が使う型とプロトコル。何にも依存しない。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
from pydantic import BaseModel, Field

#: BitVLAのLIBEROチェックポイントが受け取る画像の並び順
IMAGE_ORDER: tuple[str, ...] = ("full_image", "wrist_image")

#: 生のproprio値の次元数
STATE_DIM: int = 8

#: 1チャンクあたりの行動ステップ数
CHUNK_SIZE: int = 8

#: 行動の次元数（EEF 6自由度とグリッパ）
ACTION_DIM: int = 7

#: 視覚エンコーダーの入力解像度
VISION_INPUT_SIZE: int = 224


class InferParams(BaseModel):
    """推論の指定。実験側とAPI側で共有する。"""

    threads: int = Field(default=4, ge=1, le=256, description="推論スレッド数")
    n_batch: int = Field(default=512, ge=1, description="LLM のバッチサイズ")
    n_ctx: int = Field(default=2048, ge=1, description="LLM のコンテキスト長")
    num_images: int = Field(default=2, ge=1, le=2, description="送る画像の枚数")
    noise_seed: int = Field(default=0, description="行動ノイズのシード")


@dataclass
class Observation:
    """1時刻の観測。画像はHWCのuint8。"""

    images: dict[str, np.ndarray]
    state: np.ndarray
    instruction: str

    def ordered_images(self, num_images: int = 2) -> list[tuple[str, np.ndarray]]:
        names = [n for n in IMAGE_ORDER if n in self.images][:num_images]
        return [(n, self.images[n]) for n in names]


@dataclass
class ActionChunk:
    """推論が返す行動チャンク。"""

    actions: np.ndarray  # (chunk_size, action_dim)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def chunk_size(self) -> int:
        return int(self.actions.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])


class ActionPredictor(Protocol):
    """推論の最小の形。evaluationとapi/routersはこれにだけ依存する。"""

    def predict(self, observation: Observation, num_images: int = 2) -> ActionChunk: ...


def as_float_list(values: Sequence[float] | np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values).reshape(-1)]
