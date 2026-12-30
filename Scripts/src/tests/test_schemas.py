"""schemas層。APIの型と内部の型。"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.schemas.common import ACTION_DIM, CHUNK_SIZE, IMAGE_ORDER, ActionChunk, InferParams, Observation
from src.schemas.contract import InferRequest, VisualizeRequest
from src.schemas.experiment import RunConfig, RunResult


def test_infer_params_rejects_out_of_range_values():
    with pytest.raises(ValidationError):
        InferParams(threads=0)
    with pytest.raises(ValidationError):
        InferParams(num_images=3)


def test_infer_request_requires_a_nonempty_instruction():
    with pytest.raises(ValidationError):
        InferRequest(instruction="", state=[0.0] * 8, full_image_png_b64="x")


def test_infer_request_counts_images():
    single = InferRequest(instruction="go", state=[0.0] * 8, full_image_png_b64="x")
    both = InferRequest(instruction="go", state=[0.0] * 8, full_image_png_b64="x", wrist_image_png_b64="y")
    assert single.num_images() == 1
    assert both.num_images() == 2


def test_visualize_request_defaults_to_no_reference():
    request = VisualizeRequest(actions=np.zeros((CHUNK_SIZE, ACTION_DIM)).tolist())
    assert request.reference is None
    assert request.title


def test_observation_ordered_images_skips_missing_cameras():
    observation = Observation(
        images={IMAGE_ORDER[1]: np.zeros((4, 4, 3), dtype=np.uint8)},
        state=np.zeros(8, dtype=np.float32),
        instruction="x",
    )
    assert [name for name, _ in observation.ordered_images()] == [IMAGE_ORDER[1]]


def test_action_chunk_reports_its_shape():
    chunk = ActionChunk(actions=np.zeros((CHUNK_SIZE, ACTION_DIM), dtype=np.float32))
    assert chunk.chunk_size == CHUNK_SIZE
    assert chunk.action_dim == ACTION_DIM


def test_run_result_latency_uses_the_median():
    result = RunResult(
        config=RunConfig(name="x"),
        observation=Observation(images={}, state=np.zeros(8), instruction="x"),
        chunk=ActionChunk(actions=np.zeros((CHUNK_SIZE, ACTION_DIM), dtype=np.float32)),
        latencies_ms=[10.0, 30.0, 20.0],
    )
    assert result.latency_ms == 20.0
    assert result.latency_spread_ms == 20.0
