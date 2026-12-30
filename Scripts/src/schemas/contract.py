"""外部契約。内部のRunResultとは連動させない。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.schemas.common import ACTION_DIM, CHUNK_SIZE, STATE_DIM


class HealthResponse(BaseModel):
    status: str = Field(description="ok のとき推論可能")
    model_type: str = Field(default="bitvla")
    dataset_name: str = Field(description="正規化に使うデータセット名")
    weight_bytes: dict[str, int] = Field(description="GGUF モジュールごとのサイズ")
    threads: int
    chunk_size: int = CHUNK_SIZE
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM


class InferRequest(BaseModel):
    instruction: str = Field(min_length=1, description="タスク指示")
    state: list[float] = Field(description=f"生の proprio 値 {STATE_DIM} 次元")
    full_image_png_b64: str = Field(min_length=1, description="外部カメラ画像の PNG（base64）")
    wrist_image_png_b64: str | None = Field(default=None, description="手首カメラ画像の PNG（base64）")

    def num_images(self) -> int:
        return 2 if self.wrist_image_png_b64 else 1


class InferResponse(BaseModel):
    actions: list[list[float]] = Field(description="非正規化された行動チャンク")
    gripper_mapped: list[float] = Field(description="環境の値（-1 が開、+1 が閉）に変換したグリッパ値")
    chunk_size: int
    action_dim: int
    stage_ms: dict[str, float] = Field(description="model-server が返す処理ごとの時間")
    latency_ms: float = Field(description="クライアント側で測った往復時間")


class VisualizeRequest(BaseModel):
    actions: list[list[float]] = Field(description="描画する行動チャンク")
    reference: list[list[float]] | None = Field(default=None, description="並べて描く参照行動")
    title: str = Field(default="action chunk")
