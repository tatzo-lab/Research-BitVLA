"""API。全エンドポイントの応答、入力の検証で422を返す場合、画像の幅と高さのヘッダー。"""

from __future__ import annotations

import numpy as np

from src.reporting.encode import array_to_png_b64, array_to_png_bytes, png_size
from src.schemas.common import ACTION_DIM, CHUNK_SIZE, STATE_DIM, VISION_INPUT_SIZE


def _png(height: int = 256, width: int = 256) -> bytes:
    rng = np.random.default_rng(3)
    return array_to_png_bytes((rng.random((height, width, 3)) * 255).astype(np.uint8))


def test_health_reports_the_loaded_model(api_client):
    body = api_client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_type"] == "bitvla"
    assert body["dataset_name"] == "libero_spatial_no_noops"
    assert body["chunk_size"] == CHUNK_SIZE
    assert body["action_dim"] == ACTION_DIM
    assert body["state_dim"] == STATE_DIM
    assert sum(body["weight_bytes"].values()) > 1_000_000_000


def test_health_without_a_model_is_still_answerable(api_client_without_model):
    body = api_client_without_model.get("/health").json()
    assert body["status"] == "unavailable"
    assert body["weight_bytes"] == {}


def test_normalize_returns_a_256_png_with_size_headers(api_client_without_model):
    response = api_client_without_model.post(
        "/normalize", files={"image": ("a.png", _png(300, 180), "image/png")}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["X-Width"] == "256"
    assert response.headers["X-Height"] == "256"
    assert png_size(response.content) == (256, 256)


def test_preprocess_returns_the_vision_encoder_input_size(api_client_without_model):
    response = api_client_without_model.post(
        "/preprocess", files={"image": ("a.png", _png(), "image/png")}
    )
    assert response.status_code == 200
    assert response.headers["X-Width"] == str(VISION_INPUT_SIZE)
    assert png_size(response.content) == (VISION_INPUT_SIZE, VISION_INPUT_SIZE)


def test_normalize_rejects_an_empty_upload(api_client_without_model):
    response = api_client_without_model.post("/normalize", files={"image": ("a.png", b"", "image/png")})
    assert response.status_code == 422


def test_preprocess_rejects_bytes_that_are_not_an_image(api_client_without_model):
    response = api_client_without_model.post(
        "/preprocess", files={"image": ("a.png", b"not-an-image", "image/png")}
    )
    assert response.status_code == 422


def test_visualize_returns_a_png_with_size_headers(api_client_without_model):
    actions = np.zeros((CHUNK_SIZE, ACTION_DIM)).tolist()
    response = api_client_without_model.post("/visualize", json={"actions": actions, "title": "t"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    width, height = png_size(response.content)
    assert (str(width), str(height)) == (response.headers["X-Width"], response.headers["X-Height"])


def test_visualize_rejects_a_wrong_action_width(api_client_without_model):
    response = api_client_without_model.post("/visualize", json={"actions": np.zeros((4, 3)).tolist()})
    assert response.status_code == 422


def test_infer_without_a_model_answers_503(api_client_without_model, observation):
    response = api_client_without_model.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images["full_image"]),
    })
    assert response.status_code == 503


def test_visualize_rejects_a_reference_of_another_shape(api_client_without_model):
    response = api_client_without_model.post("/visualize", json={
        "actions": np.zeros((CHUNK_SIZE, ACTION_DIM)).tolist(),
        "reference": np.zeros((4, ACTION_DIM)).tolist(),
    })
    assert response.status_code == 422


def test_infer_rejects_a_state_of_the_wrong_length(api_client, observation):
    response = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": [0.0] * 4,
        "full_image_png_b64": array_to_png_b64(observation.images["full_image"]),
    })
    assert response.status_code == 422


def test_infer_rejects_an_empty_instruction(api_client, observation):
    response = api_client.post("/infer", json={
        "instruction": "",
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images["full_image"]),
    })
    assert response.status_code == 422


def test_infer_rejects_an_unreadable_image(api_client, observation):
    response = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": "not-base64-png",
    })
    assert response.status_code == 422


def test_infer_returns_a_chunk_and_the_mapped_gripper(api_client, observation):
    response = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images["full_image"]),
        "wrist_image_png_b64": array_to_png_b64(observation.images["wrist_image"]),
    })
    assert response.status_code == 200
    body = response.json()
    assert body["chunk_size"] == CHUNK_SIZE
    assert body["action_dim"] == ACTION_DIM
    assert len(body["actions"]) == CHUNK_SIZE
    assert all(len(row) == ACTION_DIM for row in body["actions"])
    assert len(body["gripper_mapped"]) == CHUNK_SIZE
    raw = np.asarray(body["actions"], dtype=np.float32)
    assert np.allclose(np.asarray(body["gripper_mapped"]), 1.0 - 2.0 * raw[:, -1], atol=1e-5)
    assert body["stage_ms"]["model_total_ms"] > 0
    assert body["latency_ms"] > 0


def test_visualize_accepts_the_chunk_returned_by_infer(api_client, observation):
    infer = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images["full_image"]),
        "wrist_image_png_b64": array_to_png_b64(observation.images["wrist_image"]),
    }).json()
    response = api_client.post("/visualize", json={"actions": infer["actions"], "title": "from /infer"})
    assert response.status_code == 200
    assert png_size(response.content)[0] > 800
