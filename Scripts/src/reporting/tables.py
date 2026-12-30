"""表の整形。markdownで返す。"""

from __future__ import annotations

from typing import Sequence

#: GGUFモジュールの識別子と、表に出す日本語の対応
MODULE_LABELS: dict[str, str] = {
    "llm": "言語",
    "mmproj": "視覚",
    "state_proj": "手先の状態",
    "action_expert": "行動",
}

#: model-serverが返す処理名と、表に出す日本語の対応
STAGE_LABELS: dict[str, str] = {
    "vision_ms": "視覚エンコーダー",
    "state_proj_ms": "手先の状態の射影",
    "llm_ms": "言語モデル",
    "action_head_ms": "行動ヘッド",
    "model_total_ms": "model-server内の合計",
}


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """行ごとに列数がそろったmarkdownの表を返す。"""
    width = len(headers)
    for row in rows:
        if len(row) != width:
            raise ValueError(f"列数が合わない: {len(row)} != {width}")
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def format_bytes_mb(value: int) -> str:
    return f"{value / 1e6:.1f} MB"


def format_ms(value: float) -> str:
    return f"{value:.0f} ms"


def format_seconds(value_ms: float) -> str:
    return f"{value_ms / 1000:.1f} s"
