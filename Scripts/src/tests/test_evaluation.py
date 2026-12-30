"""evaluation層。指標の定義と計測の手順。"""

from __future__ import annotations

import numpy as np

from src.evaluation.evaluator import measure, median_stage_ms
from src.evaluation.metrics import (
    ACTION_DIM_NAMES,
    chunk_l1,
    direction_cosine,
    gripper_agreement,
    map_gripper_to_sim,
    per_dim_l1,
    summarize,
)
from src.schemas.common import ActionChunk, InferParams, Observation
from src.schemas.experiment import RunConfig


def test_action_dim_names_cover_all_seven_dimensions():
    assert len(ACTION_DIM_NAMES) == 7
    assert ACTION_DIM_NAMES[-1] == "gripper"


def test_map_gripper_to_sim_is_the_affine_map():
    actions = np.zeros((3, 7), dtype=np.float32)
    actions[:, -1] = [0.0, 0.5, 1.0]
    mapped = map_gripper_to_sim(actions)
    assert np.allclose(mapped[:, -1], [1.0, 0.0, -1.0])
    assert np.allclose(mapped[:, :6], actions[:, :6])


def test_map_gripper_to_sim_does_not_modify_the_input():
    actions = np.ones((2, 7), dtype=np.float32)
    map_gripper_to_sim(actions)
    assert np.allclose(actions, 1.0)


def test_chunk_l1_and_per_dim_l1_agree_on_average():
    predicted = np.zeros((4, 7), dtype=np.float32)
    reference = np.ones((4, 7), dtype=np.float32)
    assert chunk_l1(predicted, reference) == 1.0
    assert np.allclose(per_dim_l1(predicted, reference), np.ones(7))


def test_gripper_agreement_counts_matching_signs():
    predicted = np.zeros((4, 7), dtype=np.float32)
    reference = np.zeros((4, 7), dtype=np.float32)
    predicted[:, -1] = [1.0, 1.0, -1.0, -1.0]
    reference[:, -1] = [1.0, -1.0, -1.0, 1.0]
    assert gripper_agreement(predicted, reference) == 0.5


def test_direction_cosine_is_one_for_parallel_translations():
    predicted = np.zeros((2, 7), dtype=np.float32)
    reference = np.zeros((2, 7), dtype=np.float32)
    predicted[:, :3] = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    reference[:, :3] = [[3.0, 0.0, 0.0], [0.0, 5.0, 0.0]]
    assert direction_cosine(predicted, reference) == 1.0


def test_direction_cosine_ignores_zero_length_steps():
    predicted = np.zeros((2, 7), dtype=np.float32)
    reference = np.zeros((2, 7), dtype=np.float32)
    assert direction_cosine(predicted, reference) == 0.0


def test_summarize_maps_the_gripper_before_measuring():
    predicted = np.zeros((2, 7), dtype=np.float32)
    predicted[:, -1] = 1.0
    reference = np.zeros((2, 7), dtype=np.float32)
    reference[:, -1] = -1.0
    metrics = summarize(predicted, reference)
    assert metrics["gripper_l1"] == 0.0
    assert metrics["gripper_agreement"] == 1.0


class _StubPredictor:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, observation: Observation, num_images: int = 2) -> ActionChunk:
        self.calls += 1
        actions = np.zeros((8, 7), dtype=np.float32)
        actions[:, 0] = 0.1 * self.calls
        return ActionChunk(actions=actions, timings_ms={"model_total_ms": 12.0})


def test_measure_runs_warmup_then_repeats():
    predictor = _StubPredictor()
    observation = Observation(images={}, state=np.zeros(8, dtype=np.float32), instruction="x")
    config = RunConfig(name="stub", params=InferParams(), repeats=3, warmup=2)
    result = measure(predictor, observation, config, peak_rss_fn=lambda: 2048)
    assert predictor.calls == 5
    assert len(result.latencies_ms) == 3
    assert result.peak_rss_bytes == 2048
    assert result.stage_ms["model_total_ms"] == 12.0


def test_measure_fills_metrics_when_a_reference_is_given():
    predictor = _StubPredictor()
    observation = Observation(images={}, state=np.zeros(8, dtype=np.float32), instruction="x")
    reference = np.zeros((8, 7), dtype=np.float32)
    reference[:, -1] = 1.0
    result = measure(predictor, observation, RunConfig(name="stub", repeats=1, warmup=0), reference=reference)
    assert result.per_dim_l1 is not None and result.per_dim_l1.shape == (7,)
    assert "chunk_l1" in result.metrics


def test_median_stage_ms_takes_the_median_per_stage():
    runs = [{"llm_ms": 10.0, "vision_ms": 1.0}, {"llm_ms": 30.0, "vision_ms": 3.0}, {"llm_ms": 20.0, "vision_ms": 2.0}]
    assert median_stage_ms(runs) == {"llm_ms": 20.0, "vision_ms": 2.0}


def test_median_stage_ms_handles_no_runs():
    assert median_stage_ms([]) == {}


def test_measure_reports_median_stage_times(): 
    predictor = _StubPredictor()
    observation = Observation(images={}, state=np.zeros(8, dtype=np.float32), instruction="x")
    result = measure(predictor, observation, RunConfig(name="stub", repeats=3, warmup=0))
    assert result.stage_ms == {"model_total_ms": 12.0}


def test_latency_spread_is_zero_for_a_single_run():
    predictor = _StubPredictor()
    observation = Observation(images={}, state=np.zeros(8, dtype=np.float32), instruction="x")
    result = measure(predictor, observation, RunConfig(name="stub", repeats=1, warmup=0))
    assert result.latency_spread_ms == 0.0
    assert result.latency_ms > 0.0
