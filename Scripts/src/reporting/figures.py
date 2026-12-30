"""記事に載せる図。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import ACTION_DIM_NAMES


def save_observation_figure(
    images: dict[str, np.ndarray],
    instruction: str,
    path: str | Path,
    state: np.ndarray | None = None,
) -> Path:
    """入力画像を並べた図。"""
    names = list(images)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.6))
    axes = np.atleast_1d(axes)
    for axis, name in zip(axes, names):
        image = np.asarray(images[name])
        axis.imshow(image)
        axis.set_title(f"{name}  {image.shape[1]}x{image.shape[0]}", fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
    subtitle = f'instruction: "{instruction}"'
    if state is not None:
        values = ", ".join(f"{v:.3f}" for v in np.asarray(state).reshape(-1))
        subtitle += f"\nstate(8): [{values}]"
    fig.suptitle(subtitle, fontsize=9)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_action_chunk_figure(
    predicted: np.ndarray,
    path: str | Path,
    reference: np.ndarray | None = None,
    title: str = "action chunk",
    labels: tuple[str, str] = ("BitVLA", "scripted"),
) -> Path:
    """行動チャンクを次元ごとに折れ線で描く。参照があれば重ねる。"""
    predicted = np.asarray(predicted, dtype=np.float32)
    steps = np.arange(predicted.shape[0])
    fig, axes = plt.subplots(1, 7, figsize=(16.5, 2.9), sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(steps, predicted[:, index], marker="o", ms=3, lw=1.4, color="#1f77b4", label=labels[0])
        if reference is not None:
            axis.plot(
                steps,
                np.asarray(reference, dtype=np.float32)[:, index],
                marker="s", ms=3, lw=1.2, ls="--", color="#d62728", label=labels[1],
            )
        axis.set_title(ACTION_DIM_NAMES[index], fontsize=10)
        axis.axhline(0.0, color="#999999", lw=0.6)
        axis.set_xlabel("step in chunk", fontsize=8)
        axis.tick_params(labelsize=8)
    axes[0].set_ylabel("action value", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=9, ncol=2)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = Path(path)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_latency_breakdown_figure(
    labels: list[str],
    stage_ms: dict[str, list[float]],
    path: str | Path,
    title: str = "latency breakdown (CPU)",
    total_ms: list[float] | None = None,
) -> Path:
    """条件ごとに、処理別の時間を積み上げ棒で描く。棒の上の数値はtotal_ms、省略時は処理別の時間の和。"""
    fig, axis = plt.subplots(figsize=(7.6, 3.8))
    bottom = np.zeros(len(labels))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    for (stage, values), color in zip(stage_ms.items(), colors):
        array = np.asarray(values, dtype=np.float64)
        axis.bar(labels, array, bottom=bottom, label=stage, color=color)
        bottom += array
    totals = bottom if total_ms is None else total_ms
    for index, (top, total) in enumerate(zip(bottom, totals)):
        axis.text(index, top * 1.01, f"{total / 1000:.1f}s", ha="center", fontsize=9)
    axis.set_ylabel("time per action chunk [ms]", fontsize=9)
    axis.set_title(title, fontsize=11)
    axis.legend(fontsize=9)
    axis.tick_params(labelsize=9)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_frames_figure(
    rows: list[tuple[str, list[np.ndarray]]],
    steps: list[int],
    path: str | Path,
    title: str = "",
) -> Path:
    """行ごとに、指定した時刻のカメラ画像を並べる。"""
    fig, axes = plt.subplots(len(rows), len(steps), figsize=(2.3 * len(steps), 2.5 * len(rows)))
    axes = np.atleast_2d(axes)
    for row_axes, (label, frames) in zip(axes, rows):
        for axis, step, frame in zip(row_axes, steps, frames):
            axis.imshow(np.asarray(frame))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"t={step}", fontsize=9)
        row_axes[0].set_ylabel(label, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_distance_figure(    series: dict[str, np.ndarray],
    path: str | Path,
    title: str = "",
) -> Path:
    """手先と物体の距離を時刻に沿って描く。seriesは {凡例: 距離の列}。"""
    fig, axis = plt.subplots(figsize=(7.6, 3.8))
    for label, values in series.items():
        style = "-" if label.startswith("LIBERO") else "--"
        axis.plot(np.asarray(values) * 100, ls=style, lw=1.4, label=label)
    axis.set_xlabel("control step (20 Hz)", fontsize=9)
    axis.set_ylabel("gripper to cube [cm]", fontsize=9)
    axis.set_ylim(bottom=0)
    axis.tick_params(labelsize=8)
    axis.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    if title:
        axis.set_title(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
