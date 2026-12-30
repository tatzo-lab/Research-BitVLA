"""実験の設定と結果。内部用。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.schemas.common import ActionChunk, InferParams, Observation


@dataclass
class RunConfig:
    """1条件の実験設定。"""

    name: str
    params: InferParams = field(default_factory=InferParams)
    repeats: int = 2
    warmup: int = 1


@dataclass
class RunResult:
    """1条件の実験結果。テンソルを持つので内部専用。"""

    config: RunConfig
    observation: Observation
    chunk: ActionChunk
    latencies_ms: list[float] = field(default_factory=list)
    stage_ms: dict[str, float] = field(default_factory=dict)
    peak_rss_bytes: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    per_dim_l1: np.ndarray | None = None

    @property
    def latency_ms(self) -> float:
        """代表値は最終実行ではなく中央値を使う。"""
        return float(np.median(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def latency_spread_ms(self) -> float:
        if len(self.latencies_ms) < 2:
            return 0.0
        return float(max(self.latencies_ms) - min(self.latencies_ms))
