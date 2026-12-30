#!/usr/bin/env python3
"""動作確認。robosuiteのLiftの最初の観測をCPUで推論し、入出力の図を書き出す。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset.simulator import ground_truth_chunk, scripted_episode
from src.evaluation.evaluator import measure
from src.evaluation.metrics import ACTION_DIM_NAMES, map_gripper_to_sim
from src.model.network import ModelServer, resolve_paths
from src.model.pipeline import BitVlaPipeline
from src.reporting.figures import save_action_chunk_figure, save_observation_figure
from src.reporting.tables import MODULE_LABELS, STAGE_LABELS, format_bytes_mb, markdown_table
from src.schemas.common import CHUNK_SIZE, InferParams
from src.schemas.experiment import RunConfig

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="lift")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--exp-dir", type=Path, default=Path(__file__).resolve().parent / "exp")
    parser.add_argument("--images-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    args.images_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_paths()
    paths.check()
    episode = scripted_episode(args.task, args.seed)
    observation = episode.observations[args.step]
    reference = ground_truth_chunk(episode.actions, args.step, CHUNK_SIZE)

    params = InferParams(threads=args.threads, num_images=2)
    server = ModelServer(paths=paths, params=params, port=args.port, log_path=args.exp_dir / "demo_server.log")
    with server:
        pipeline = BitVlaPipeline(client_module_dir=paths.client_module_dir, port=args.port)
        result = measure(
            pipeline,
            observation,
            RunConfig(name="demo", params=params, repeats=args.repeats, warmup=1),
            reference=reference,
        )
    result.peak_rss_bytes = server.peak_rss_bytes()

    mapped = map_gripper_to_sim(result.chunk.actions)
    input_figure = save_observation_figure(
        observation.images, observation.instruction,
        args.images_dir / "demo_input.png", state=observation.state,
    )
    action_figure = save_action_chunk_figure(
        mapped, args.images_dir / "demo_action_chunk.png", reference=reference,
        title=f"{args.task} seed {args.seed} step {args.step}: predicted chunk vs scripted actions",
    )

    weights = paths.weight_bytes()
    print("## モジュールごとの重み\n")
    print(markdown_table(
        ["モジュール", "ファイル", "サイズ"],
        [[MODULE_LABELS[name], f"`{paths.gguf(name).name}`", format_bytes_mb(size)]
         for name, size in weights.items()]
        + [["合計", "-", format_bytes_mb(sum(weights.values()))]],
    ))
    print("\n## 処理ごとの時間（1 チャンク）\n")
    print(markdown_table(
        ["処理", "時間"],
        [[label, f"{result.stage_ms.get(key, 0.0):.0f} ms"] for key, label in STAGE_LABELS.items()]
        + [["クライアントから見た往復", f"{result.latency_ms:.0f} ms"],
           ["ピークRSS", format_bytes_mb(result.peak_rss_bytes)]],
    ))
    print("\n## 行動チャンク（グリッパ値は変換後）\n")
    print(markdown_table(
        ["step", *ACTION_DIM_NAMES],
        [[index, *[f"{v:+.3f}" for v in row]] for index, row in enumerate(mapped)],
    ))
    print("\n## スクリプトの行動との差\n")
    assert result.per_dim_l1 is not None
    print(markdown_table(
        ["次元", *ACTION_DIM_NAMES],
        [["平均絶対誤差", *[f"{v:.3f}" for v in result.per_dim_l1]]],
    ))
    print()
    print(markdown_table(["指標", "値"], [[k, f"{v:.4f}"] for k, v in result.metrics.items()]))

    payload = {
        "instruction": observation.instruction,
        "task": args.task,
        "seed": args.seed,
        "step": args.step,
        "num_steps": episode.num_steps,
        "scripted_success": episode.success,
        "threads": args.threads,
        "weight_bytes": weights,
        "weight_bytes_total": sum(weights.values()),
        "peak_rss_bytes": result.peak_rss_bytes,
        "latency_ms": result.latency_ms,
        "latencies_ms": result.latencies_ms,
        "stage_ms": result.stage_ms,
        "state": observation.state.tolist(),
        "actions_raw": result.chunk.actions.tolist(),
        "actions_mapped": mapped.tolist(),
        "reference": reference.tolist(),
        "per_dim_l1": np.asarray(result.per_dim_l1).tolist(),
        "metrics": result.metrics,
        "figures": [str(input_figure), str(action_figure)],
    }
    (args.exp_dir / "demo.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.exp_dir / 'demo.json'}, {input_figure}, {action_figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
