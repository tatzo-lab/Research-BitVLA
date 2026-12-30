"""BitVLAの出力の後処理。

model-serverは非正規化された行動チャンクをそのまま返す。ロボット固有の後処理は
利用側が行う。LIBEROの環境に合わせる処理をここに置く。
"""

from __future__ import annotations

import numpy as np

GRIPPER_INDEX = -1


def binarize_gripper(actions: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """グリッパ次元を-1（開）か+1（閉）にする。"""
    out = np.array(actions, dtype=np.float32, copy=True)
    out[..., GRIPPER_INDEX] = np.where(out[..., GRIPPER_INDEX] > threshold, 1.0, -1.0)
    return out
