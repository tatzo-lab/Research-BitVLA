#!/usr/bin/env python3
"""推論速度とメモリ。スレッド数と画像枚数を変えて、時間とピークRSSを測定する。

条件ごとに子プロセスを立てる。失敗した条件は状態として記録し、残りは続行する。
結果は1条件ごとにJSONLへ追記するので、途中で失敗しても、終わった条件の結果は残る。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.dataset.simulator import ground_truth_chunk, scripted_episode
from src.evaluation.evaluator import measure
from src.evaluation.metrics import map_gripper_to_sim
from src.model.network import ModelServer, resolve_paths
from src.model.pipeline import BitVlaPipeline
from src.reporting.figures import save_action_chunk_figure, save_latency_breakdown_figure, save_observation_figure
from src.reporting.tables import format_bytes_mb, markdown_table
from src.schemas.common import CHUNK_SIZE, InferParams
from src.schemas.experiment import RunConfig

#: (スレッド数, 画像枚数)の測定条件
CONDITIONS: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (4, 2))

#: 記事の図に載せる代表条件
REPRESENTATIVE = (4, 2)


def condition_name(threads: int, num_images: int) -> str:
    return f"t{threads}_img{num_images}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="lift")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--port", type=int, default=5565)
    parser.add_argument("--exp-dir", type=Path, default=Path(__file__).resolve().parent / "exp")
    parser.add_argument("--images-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    parser.add_argument("--condition", type=str, default=None, help="子プロセス用。t<スレッド数>_img<枚数>")
    return parser.parse_args()


def run_one(args: argparse.Namespace, threads: int, num_images: int) -> dict:
    """1条件を測定し、代表条件なら入力と出力も書き出す。"""
    paths = resolve_paths()
    paths.check()
    episode = scripted_episode(args.task, args.seed)
    observation = episode.observations[args.step]
    reference = ground_truth_chunk(episode.actions, args.step, CHUNK_SIZE)

    params = InferParams(threads=threads, num_images=num_images)
    name = condition_name(threads, num_images)
    server = ModelServer(
        paths=paths, params=params, port=args.port,
        log_path=args.exp_dir / f"benchmark_server_{name}.log",
    )
    with server:
        pipeline = BitVlaPipeline(client_module_dir=paths.client_module_dir, port=args.port)
        result = measure(
            pipeline, observation,
            RunConfig(name=name, params=params, repeats=args.repeats, warmup=1),
            reference=reference,
        )
    result.peak_rss_bytes = server.peak_rss_bytes()

    record = {
        "condition": name,
        "threads": threads,
        "num_images": num_images,
        "status": "ok",
        "latency_ms": result.latency_ms,
        "latencies_ms": result.latencies_ms,
        "latency_spread_ms": result.latency_spread_ms,
        "stage_ms": result.stage_ms,
        "peak_rss_bytes": result.peak_rss_bytes,
        "metrics": result.metrics,
        "per_dim_l1": np.asarray(result.per_dim_l1).tolist(),
        "actions_mapped": map_gripper_to_sim(result.chunk.actions).tolist(),
        "reference": reference.tolist(),
    }
    if (threads, num_images) == REPRESENTATIVE:
        args.images_dir.mkdir(parents=True, exist_ok=True)
        images = dict(observation.ordered_images(num_images=num_images))
        input_figure = save_observation_figure(
            images, observation.instruction,
            args.images_dir / "benchmark_input.png", state=observation.state,
        )
        action_figure = save_action_chunk_figure(
            map_gripper_to_sim(result.chunk.actions),
            args.images_dir / "benchmark_action_chunk.png", reference=reference,
            title=f"representative condition {name}: this observation was processed in every condition",
        )
        record["figures"] = [str(input_figure), str(action_figure)]
    return record


def main() -> int:
    args = parse_args()
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.exp_dir / "benchmark.jsonl"

    if args.condition:
        threads, num_images = (int(part.lstrip("timg")) for part in args.condition.split("_"))
        record = run_one(args, threads, num_images)
        with jsonl.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({k: record[k] for k in ("condition", "status", "latency_ms", "peak_rss_bytes")}))
        return 0

    jsonl.write_text("")
    for threads, num_images in CONDITIONS:
        name = condition_name(threads, num_images)
        print(f"== {name} ==", flush=True)
        command = [sys.executable, __file__, "--condition", name,
                   "--task", args.task, "--seed", str(args.seed),
                   "--step", str(args.step), "--repeats", str(args.repeats),
                   "--port", str(args.port), "--exp-dir", str(args.exp_dir),
                   "--images-dir", str(args.images_dir)]
        completed = subprocess.run(command, cwd=str(Path(__file__).resolve().parent))
        if completed.returncode != 0:
            with jsonl.open("a") as handle:
                handle.write(json.dumps({
                    "condition": name, "threads": threads, "num_images": num_images,
                    "status": f"failed(exit={completed.returncode})",
                }, ensure_ascii=False) + "\n")
            print(f"{name} は失敗した（exit={completed.returncode}）。残りを続ける", flush=True)

    records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    ok = [r for r in records if r["status"] == "ok"]
    if ok:
        labels = [r["condition"] for r in ok]
        stage_ms = {
            stage: [r["stage_ms"].get(f"{stage}_ms", 0.0) for r in ok]
            for stage in ("vision", "llm", "action_head")
        }
        figure = save_latency_breakdown_figure(
            labels, stage_ms, args.images_dir / "benchmark_latency.png",
            title="BitVLA on CPU: time per action chunk by threads and image count",
            total_ms=[r["latency_ms"] for r in ok],
        )
        print("\n## 条件ごとの時間とメモリー\n")
        print(markdown_table(
            ["条件", "スレッド", "画像", "合計", "視覚エンコーダー", "言語モデル", "ピークRSS", "2回の測定の差", "手先の行動の平均絶対誤差"],
            [[r["condition"], r["threads"], r["num_images"],
              f"{r['latency_ms'] / 1000:.1f} s",
              f"{r['stage_ms'].get('vision_ms', 0) / 1000:.1f} s",
              f"{r['stage_ms'].get('llm_ms', 0) / 1000:.1f} s",
              format_bytes_mb(r["peak_rss_bytes"]),
              f"{r['latency_spread_ms'] / 1000:.1f} s",
              f"{r['metrics']['eef_l1']:.3f}"] for r in ok],
        ))
        print(f"\nwrote {jsonl}, {figure}")
    failed = [r for r in records if r["status"] != "ok"]
    if failed:
        print("\n失敗した条件: " + ", ".join(f"{r['condition']}({r['status']})" for r in failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
