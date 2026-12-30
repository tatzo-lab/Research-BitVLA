"""reporting層。図の幅と高さ、表の整形。"""

from __future__ import annotations

import numpy as np
import pytest

from src.reporting.encode import (
    array_to_png_b64,
    array_to_png_bytes,
    png_b64_to_array,
    png_bytes_to_array,
    png_size,
)
from src.reporting.figures import (
    save_action_chunk_figure,
    save_latency_breakdown_figure,
    save_observation_figure,
)
from src.reporting.tables import (
    MODULE_LABELS,
    STAGE_LABELS,
    format_bytes_mb,
    format_ms,
    format_seconds,
    markdown_table,
)


def test_png_round_trip_keeps_pixels():
    image = (np.random.default_rng(1).random((12, 20, 3)) * 255).astype(np.uint8)
    assert np.array_equal(png_bytes_to_array(array_to_png_bytes(image)), image)
    assert np.array_equal(png_b64_to_array(array_to_png_b64(image)), image)


def test_png_size_reports_width_then_height():
    image = np.zeros((7, 13, 3), dtype=np.uint8)
    assert png_size(array_to_png_bytes(image)) == (13, 7)


def test_markdown_table_rejects_ragged_rows():
    with pytest.raises(ValueError):
        markdown_table(["a", "b"], [[1]])


def test_markdown_table_has_a_separator_row():
    table = markdown_table(["a", "b"], [[1, 2]])
    assert table.splitlines()[1] == "|---|---|"


def test_stage_labels_cover_every_reported_stage():
    assert list(STAGE_LABELS) == [
        "vision_ms", "state_proj_ms", "llm_ms", "action_head_ms", "model_total_ms",
    ]
    assert all(key.endswith("_ms") and label for key, label in STAGE_LABELS.items())


def test_module_labels_are_nonempty():
    assert all(key and label for key, label in MODULE_LABELS.items())


def test_number_formatters():
    assert format_bytes_mb(1_500_000) == "1.5 MB"
    assert format_ms(1234.6) == "1235 ms"
    assert format_seconds(23400) == "23.4 s"


def test_observation_figure_is_written(tmp_path):
    images = {
        "full_image": np.zeros((256, 256, 3), dtype=np.uint8),
        "wrist_image": np.zeros((256, 256, 3), dtype=np.uint8),
    }
    path = save_observation_figure(images, "pick up the bowl", tmp_path / "obs.png", state=np.zeros(8))
    width, height = png_size(path.read_bytes())
    assert width > 300 and height > 200


def test_action_chunk_figure_accepts_a_reference(tmp_path):
    predicted = np.zeros((8, 7), dtype=np.float32)
    reference = np.ones((8, 7), dtype=np.float32)
    path = save_action_chunk_figure(predicted, tmp_path / "chunk.png", reference=reference)
    assert png_size(path.read_bytes())[0] > 800


def test_action_chunk_figure_accepts_custom_labels(tmp_path):
    predicted = np.zeros((8, 7), dtype=np.float32)
    path = save_action_chunk_figure(
        predicted, tmp_path / "labelled.png", reference=np.ones((8, 7), dtype=np.float32),
        labels=("a", "b"),
    )
    assert path.is_file()


def test_latency_breakdown_figure_is_written(tmp_path):
    path = save_latency_breakdown_figure(
        ["a", "b"], {"vision": [1000.0, 2000.0], "llm": [3000.0, 4000.0]}, tmp_path / "lat.png"
    )
    assert png_size(path.read_bytes())[0] > 400
