"""model層。前処理・後処理と、サーバー起動コマンドの組み立て。"""

from __future__ import annotations

import numpy as np
import pytest

from src.model.network import GGUF_FILES, ModelServer
from src.reporting.tables import MODULE_LABELS
from src.model.postprocess import binarize_gripper
from src.model.preprocess import preprocess_observation, resize_for_vision_encoder
from src.schemas.common import VISION_INPUT_SIZE, InferParams, Observation


def test_resize_changes_only_the_spatial_size():
    image = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    resized = resize_for_vision_encoder(image)
    assert resized.shape == (VISION_INPUT_SIZE, VISION_INPUT_SIZE, 3)
    assert resized.dtype == np.uint8


def test_resize_is_a_no_op_at_the_target_size():
    image = np.zeros((VISION_INPUT_SIZE, VISION_INPUT_SIZE, 3), dtype=np.uint8)
    assert resize_for_vision_encoder(image) is image


def test_preprocess_observation_keeps_state_and_instruction():
    observation = Observation(
        images={"full_image": np.zeros((256, 256, 3), dtype=np.uint8)},
        state=np.arange(8, dtype=np.float32),
        instruction="pick up the bowl",
    )
    processed = preprocess_observation(observation)
    assert processed.instruction == observation.instruction
    assert np.array_equal(processed.state, observation.state)
    assert processed.images["full_image"].shape[0] == VISION_INPUT_SIZE


def test_binarize_gripper_only_touches_the_last_dimension():
    actions = np.zeros((4, 7), dtype=np.float32)
    actions[:, 0] = 0.5
    actions[:, -1] = [-0.2, 0.2, 0.0, 1.0]
    out = binarize_gripper(actions)
    assert np.allclose(out[:, :6], actions[:, :6])
    assert out[:, -1].tolist() == [-1.0, 1.0, -1.0, 1.0]


def test_server_command_lists_all_four_modules(paths):
    server = ModelServer(paths=paths, params=InferParams(threads=3, n_ctx=1024), port=1234)
    command = server.command()
    assert command[0] == str(paths.server_binary)
    assert "--model-type" in command and "bitvla" in command
    for filename in GGUF_FILES.values():
        assert any(filename in part for part in command)
    assert command[command.index("--threads") + 1] == "3"
    assert command[command.index("--n-ctx") + 1] == "1024"
    assert command[command.index("--port") + 1] == "1234"


def test_module_labels_cover_every_gguf_module():
    assert set(MODULE_LABELS) == set(GGUF_FILES)


def test_weight_bytes_match_the_four_files(paths):
    weights = paths.weight_bytes()
    assert set(weights) == set(GGUF_FILES)
    assert all(size > 0 for size in weights.values())
    assert sum(weights.values()) > 1_000_000_000


def test_predict_returns_one_chunk(pipeline, observation):
    chunk = pipeline.predict(observation, num_images=2)
    assert chunk.actions.shape == (8, 7)
    assert chunk.actions.dtype == np.float32
    assert np.isfinite(chunk.actions).all()
    assert chunk.timings_ms["model_total_ms"] > 0


def test_predict_is_deterministic_for_the_same_input(pipeline, observation):
    first = pipeline.predict(observation, num_images=2).actions
    second = pipeline.predict(observation, num_images=2).actions
    assert np.allclose(first, second, atol=1e-5)


@pytest.mark.parametrize("num_images", [1, 2])
def test_predict_accepts_one_or_two_images(pipeline, observation, num_images):
    chunk = pipeline.predict(observation, num_images=num_images)
    assert chunk.actions.shape == (8, 7)
