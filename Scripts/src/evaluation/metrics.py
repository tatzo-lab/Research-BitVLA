"""指標。BitVLAのLIBEROチェックポイントとrobosuiteのグリッパの値に合わせて計算する。"""

from __future__ import annotations

import numpy as np

from src.schemas.common import ACTION_DIM

#: 行動次元の名前（EEFの移動3、回転3、グリッパ）
ACTION_DIM_NAMES: tuple[str, ...] = ("dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper")


def map_gripper_to_sim(actions: np.ndarray) -> np.ndarray:
    """グリッパ値を環境の値に変換する。

    model-serverが返すグリッパはOpenVLAのデータローダーと同じ値（0が閉、1が開）で、
    LIBEROとrobosuiteの環境は -1 = 開、+1 = 閉で表す。
    変換は``g_sim = 1 - 2 * g_raw``の1次式になる。
    """
    out = np.array(actions, dtype=np.float32, copy=True)
    out[..., -1] = 1.0 - 2.0 * out[..., -1]
    return out


def chunk_l1(predicted: np.ndarray, reference: np.ndarray) -> float:
    """チャンク全体・全次元の平均絶対誤差。"""
    return float(np.abs(np.asarray(predicted) - np.asarray(reference)).mean())


def per_dim_l1(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """次元ごとの平均絶対誤差（長さ7）。"""
    diff = np.abs(np.asarray(predicted) - np.asarray(reference))
    return diff.mean(axis=0).astype(np.float32)


def gripper_agreement(predicted: np.ndarray, reference: np.ndarray) -> float:
    """グリッパの開閉が一致したステップの割合。"""
    pred = np.sign(np.asarray(predicted)[..., -1])
    ref = np.sign(np.asarray(reference)[..., -1])
    return float((pred == ref).mean())


def direction_cosine(predicted: np.ndarray, reference: np.ndarray) -> float:
    """移動方向の一致度（チャンク平均のコサイン類似度）。"""
    pred = np.asarray(predicted)[..., :3].reshape(-1, 3)
    ref = np.asarray(reference)[..., :3].reshape(-1, 3)
    pred_norm = np.linalg.norm(pred, axis=1)
    ref_norm = np.linalg.norm(ref, axis=1)
    valid = (pred_norm > 1e-6) & (ref_norm > 1e-6)
    if not valid.any():
        return 0.0
    cos = (pred[valid] * ref[valid]).sum(axis=1) / (pred_norm[valid] * ref_norm[valid])
    return float(cos.mean())


def summarize(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """グリッパを環境の値に変換して指標をまとめる。"""
    mapped = map_gripper_to_sim(predicted)
    assert mapped.shape[-1] == ACTION_DIM
    return {
        "chunk_l1": chunk_l1(mapped, reference),
        "eef_l1": chunk_l1(mapped[..., :6], np.asarray(reference)[..., :6]),
        "gripper_l1": chunk_l1(mapped[..., 6:], np.asarray(reference)[..., 6:]),
        "gripper_agreement": gripper_agreement(mapped, reference),
        "direction_cosine": direction_cosine(mapped, reference),
    }
