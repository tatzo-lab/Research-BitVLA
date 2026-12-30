"""APIと実験コードが、同じ入力に対して同じ推論結果を返すか。

指標ではなく推論結果を比較する。前処理の順序がずれていても、
指標はたまたま一致することがある。
"""

from __future__ import annotations

import numpy as np

from src.reporting.encode import array_to_png_b64
from src.schemas.common import IMAGE_ORDER


def test_api_and_pipeline_return_the_same_action_chunk(api_client, pipeline, observation):
    direct = pipeline.predict(observation, num_images=2).actions

    body = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images[IMAGE_ORDER[0]]),
        "wrist_image_png_b64": array_to_png_b64(observation.images[IMAGE_ORDER[1]]),
    }).json()
    through_api = np.asarray(body["actions"], dtype=np.float32)

    assert through_api.shape == direct.shape
    assert np.allclose(through_api, direct, atol=1e-4), (
        f"最大差 {np.abs(through_api - direct).max():.6f}"
    )


def test_api_and_pipeline_agree_with_one_image(api_client, pipeline, observation):
    direct = pipeline.predict(observation, num_images=1).actions

    body = api_client.post("/infer", json={
        "instruction": observation.instruction,
        "state": observation.state.tolist(),
        "full_image_png_b64": array_to_png_b64(observation.images[IMAGE_ORDER[0]]),
    }).json()
    through_api = np.asarray(body["actions"], dtype=np.float32)

    assert np.allclose(through_api, direct, atol=1e-4), (
        f"最大差 {np.abs(through_api - direct).max():.6f}"
    )
