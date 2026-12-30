"""dataset層。シミュレーションの観測がLIBEROの評価手順と同じ形になっているか。"""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset.loader import decode_jpeg
from src.dataset.simulator import (
    TASKS,
    ground_truth_chunk,
    quat_to_axis_angle,
    scripted_policy,
    to_observation,
)
from src.reporting.encode import array_to_png_bytes, png_bytes_to_array
from src.schemas.common import ACTION_DIM, IMAGE_ORDER, STATE_DIM


def _raw_observation() -> dict:
    agentview = np.zeros((256, 256, 3), dtype=np.uint8)
    agentview[0, 0] = (255, 0, 0)
    wrist = np.zeros((256, 256, 3), dtype=np.uint8)
    wrist[0, 255] = (0, 255, 0)
    return {
        "agentview_image": agentview,
        "robot0_eye_in_hand_image": wrist,
        "robot0_eef_pos": np.array([0.1, 0.2, 1.0]),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
        "cube_pos": np.array([0.0, 0.0, 0.82]),
    }


def test_to_observation_flips_both_axes_and_builds_the_state():
    observation = to_observation(_raw_observation(), "pick up the red cube")
    assert list(observation.images) == list(IMAGE_ORDER)
    assert tuple(observation.images["full_image"][255, 255]) == (255, 0, 0)
    assert tuple(observation.images["wrist_image"][255, 0]) == (0, 255, 0)
    assert observation.state.shape == (STATE_DIM,)
    assert np.allclose(observation.state[:3], [0.1, 0.2, 1.0])
    assert np.allclose(observation.state[3:6], [np.pi, 0.0, 0.0], atol=1e-5)
    assert np.allclose(observation.state[6:], [0.02, -0.02])


def test_quat_to_axis_angle_of_identity_is_zero():
    assert np.allclose(quat_to_axis_angle(np.array([0.0, 0.0, 0.0, 1.0])), 0.0)


def test_scripted_lift_opens_then_closes():
    policy = scripted_policy("lift")
    raw = _raw_observation()
    first = policy(None, raw, 0)
    later = policy(None, raw, 75)
    assert first.shape == (ACTION_DIM,)
    assert first[6] == -1 and later[6] == 1
    assert np.all(np.abs(first) <= 1.0)


def test_task_instructions_are_lowercase_commands():
    for spec in TASKS.values():
        assert spec.instruction == spec.instruction.lower()
        assert spec.horizon > 0


def test_decode_jpeg_accepts_png_bytes_too():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    decoded = png_bytes_to_array(array_to_png_bytes(image))
    assert decoded.shape == (4, 6, 3)
    assert np.array_equal(decoded, image)


def test_ground_truth_chunk_pads_with_last_action():
    actions = np.arange(3 * ACTION_DIM, dtype=np.float32).reshape(3, ACTION_DIM)
    chunk = ground_truth_chunk(actions, 1, 4)
    assert chunk.shape == (4, ACTION_DIM)
    assert np.array_equal(chunk[-1], chunk[-2])


def test_scripted_episode_succeeds(episode):
    assert episode.success
    assert episode.num_steps == TASKS["lift"].horizon
    assert episode.actions.shape == (episode.num_steps, ACTION_DIM)
    assert episode.object_z.shape == (episode.num_steps + 1,)
    assert episode.object_z.max() - episode.object_z[0] > 0.04


def test_first_observation_has_an_open_gripper(episode):
    """10ステップ待ったあとの指の開き。LIBEROの評価手順と同じ、全開の状態にそろえる。"""
    assert np.allclose(np.abs(episode.observations[0].state[6:]), 0.04, atol=0.002)


@pytest.mark.parametrize("layout, table_z", [("libero", 0.90), ("default", 0.80)])
def test_layout_sets_the_table_height(layout, table_z):
    pytest.importorskip("robosuite")
    from src.dataset.simulator import run_policy

    episode = run_policy("lift", 0, scripted_policy("lift"), max_steps=1, layout=layout)
    assert abs(episode.object_z[0] - table_z) < 0.03


def test_episode_observations_are_two_rgb_images(episode):
    observation = episode.observations[0]
    assert list(observation.images) == list(IMAGE_ORDER)
    for image in observation.images.values():
        assert image.dtype == np.uint8
        assert image.shape == (256, 256, 3)
    assert observation.state.shape == (STATE_DIM,)


def test_decode_jpeg_reads_rgb(tmp_path):
    from PIL import Image

    path = tmp_path / "frame.jpg"
    Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(path, quality=95)
    frame = decode_jpeg(path.read_bytes())
    assert frame.shape == (8, 8, 3)
    assert frame.max() > 0


@pytest.mark.parametrize("num_images", [1, 2])
def test_ordered_images_respects_camera_order(episode, num_images):
    observation = episode.observations[0]
    ordered = observation.ordered_images(num_images=num_images)
    assert [name for name, _ in ordered] == list(IMAGE_ORDER[:num_images])
