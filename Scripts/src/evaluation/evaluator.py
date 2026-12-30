"""計測。ウォームアップ、繰り返し、ピークRSSをここにまとめる。"""

from __future__ import annotations

import time

import numpy as np

from src.evaluation.metrics import per_dim_l1, summarize
from src.schemas.common import ActionPredictor, Observation
from src.schemas.experiment import RunConfig, RunResult


def median_stage_ms(runs: list[dict[str, float]]) -> dict[str, float]:
    """処理ごとの時間を繰り返しの中央値にする。往復時間の代表値と取り方をそろえる。"""
    if not runs:
        return {}
    keys = sorted({key for run in runs for key in run})
    return {key: float(np.median([run[key] for run in runs if key in run])) for key in keys}


def measure(
    predictor: ActionPredictor,
    observation: Observation,
    config: RunConfig,
    reference: np.ndarray | None = None,
    peak_rss_fn=None,
) -> RunResult:
    """1条件を計測する。最後の推論の出力を結果として残す。"""
    num_images = config.params.num_images
    for _ in range(config.warmup):
        predictor.predict(observation, num_images=num_images)

    latencies: list[float] = []
    stage_runs: list[dict[str, float]] = []
    chunk = None
    for _ in range(max(1, config.repeats)):
        started = time.perf_counter()
        chunk = predictor.predict(observation, num_images=num_images)
        latencies.append((time.perf_counter() - started) * 1000.0)
        stage_runs.append({k: float(v) for k, v in chunk.timings_ms.items()})
    assert chunk is not None

    result = RunResult(
        config=config,
        observation=observation,
        chunk=chunk,
        latencies_ms=latencies,
        stage_ms=median_stage_ms(stage_runs),
        peak_rss_bytes=int(peak_rss_fn()) if peak_rss_fn else 0,
    )
    if reference is not None:
        result.metrics = summarize(chunk.actions, reference)
        from src.evaluation.metrics import map_gripper_to_sim

        result.per_dim_l1 = per_dim_l1(map_gripper_to_sim(chunk.actions), reference)
    return result
