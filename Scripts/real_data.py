#!/usr/bin/env python3
"""論文にない場面での動作。行動の一致、指示による出力の変化、BitVLAの出力で動かした結果を測定する。

robosuiteのLiftとStackをスクリプトの行動で動かし、同じ観測に対するBitVLAの出力と比較する。
あわせて、同じ観測に別タスクの指示を与えて出力の差を計算する。最後にBitVLAの出力でLiftの環境を
動かす。場面の配置は、LIBEROに合わせたものとrobosuiteの既定の2つを比較する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset.simulator import LAYOUTS, TASKS, ground_truth_chunk, run_policy, scripted_episode
from src.evaluation.metrics import ACTION_DIM_NAMES, map_gripper_to_sim, summarize
from src.model.network import ModelServer, resolve_paths
from src.model.pipeline import BitVlaPipeline
from src.model.postprocess import binarize_gripper
from src.reporting.figures import (
    save_action_chunk_figure,
    save_distance_figure,
    save_frames_figure,
    save_observation_figure,
)
from src.reporting.tables import markdown_table
from src.schemas.common import CHUNK_SIZE, InferParams, Observation

#: 指示を入れ替える相手
SWAP_PARTNER = {"lift": "stack", "stack": "lift"}

#: BitVLAの出力で動かした結果のうち、図に並べる時刻
FRAME_STEPS = [0, 40, 80, 120, 159]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=str, nargs="+", default=["lift", "stack"])
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 50, 100, 150])
    parser.add_argument("--swap-steps", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--rollout-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=5575)
    parser.add_argument("--exp-dir", type=Path, default=Path(__file__).resolve().parent / "exp")
    parser.add_argument("--images-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    return parser.parse_args()


def model_policy(pipeline: BitVlaPipeline):
    """BitVLAの行動チャンクを、環境の値（グリッパは -1が開、+1が閉）にして返す。"""
    return lambda observation, _raw, _t: binarize_gripper(
        map_gripper_to_sim(pipeline.predict(observation, num_images=2).actions))


def first_close_step(actions: np.ndarray) -> int | None:
    closed = np.flatnonzero(np.asarray(actions)[:, -1] > 0)
    return int(closed[0]) if closed.size else None


def main() -> int:
    args = parse_args()
    args.exp_dir.mkdir(parents=True, exist_ok=True)
    args.images_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_paths()
    paths.check()
    episodes = {task: scripted_episode(task, 0) for task in args.tasks}
    scripted_rollouts = {(layout, seed): scripted_episode("lift", seed, layout)
                         for layout in LAYOUTS for seed in args.rollout_seeds}
    params = InferParams(threads=args.threads, num_images=2)

    rows: list[dict] = []
    swaps: list[dict] = []
    rollouts: list[dict] = []
    model_rollouts = {}
    server = ModelServer(paths=paths, params=params, port=args.port,
                         log_path=args.exp_dir / "real_data_server.log")
    with server:
        pipeline = BitVlaPipeline(client_module_dir=paths.client_module_dir, port=args.port)

        # スクリプトの行動との比較
        for task, episode in episodes.items():
            for step in args.steps:
                if step >= episode.num_steps:
                    continue
                observation = episode.observations[step]
                reference = ground_truth_chunk(episode.actions, step, CHUNK_SIZE)
                chunk = pipeline.predict(observation, num_images=2)
                metrics = summarize(chunk.actions, reference)
                rows.append({
                    "task": task, "step": step, "instruction": observation.instruction,
                    "metrics": metrics, "actions_mapped": map_gripper_to_sim(chunk.actions).tolist(),
                    "reference": reference.tolist(),
                })
                print(f"{task} step={step} eef_l1={metrics['eef_l1']:.3f} "
                      f"grip_agree={metrics['gripper_agreement']:.2f} "
                      f"cos={metrics['direction_cosine']:.3f}", flush=True)

        # 同じ観測に別タスクの指示を与える
        for task, episode in episodes.items():
            other = SWAP_PARTNER[task]
            for step in args.swap_steps:
                if step >= episode.num_steps:
                    continue
                observation = episode.observations[step]
                swapped = Observation(images=observation.images, state=observation.state,
                                      instruction=TASKS[other].instruction)
                original_chunk = map_gripper_to_sim(pipeline.predict(observation, num_images=2).actions)
                swapped_chunk = map_gripper_to_sim(pipeline.predict(swapped, num_images=2).actions)
                swaps.append({
                    "task": task,
                    "step": step,
                    "original_instruction": observation.instruction,
                    "swapped_instruction": swapped.instruction,
                    "mean_abs_delta": float(np.abs(swapped_chunk - original_chunk).mean()),
                    "max_abs_delta": float(np.abs(swapped_chunk - original_chunk).max()),
                    "original_actions": original_chunk.tolist(),
                    "swapped_actions": swapped_chunk.tolist(),
                })
                print(f"swap {task} step={step} mean={swaps[-1]['mean_abs_delta']:.4f} "
                      f"max={swaps[-1]['max_abs_delta']:.4f}", flush=True)

        # BitVLAの出力で環境を動かす
        for layout, seed in scripted_rollouts:
            episode = run_policy("lift", seed, model_policy(pipeline), layout=layout)
            model_rollouts[layout, seed] = episode
            scripted = scripted_rollouts[layout, seed]
            rollouts.append({
                "layout": layout,
                "seed": seed,
                "success": episode.success,
                "scripted_success": scripted.success,
                "object_rise": float(episode.object_z.max() - episode.object_z[0]),
                "scripted_object_rise": float(scripted.object_z.max() - scripted.object_z[0]),
                "start_distance": float(episode.distance[0]),
                "min_distance": float(episode.distance.min()),
                "min_distance_step": int(episode.distance.argmin()),
                "first_close_step": first_close_step(episode.actions),
                "scripted_first_close_step": first_close_step(scripted.actions),
                "distance": episode.distance.tolist(),
                "actions": episode.actions.tolist(),
            })
            print(f"rollout {layout} seed={seed} success={episode.success} "
                  f"rise={rollouts[-1]['object_rise']:.3f} close={rollouts[-1]['first_close_step']} "
                  f"min={rollouts[-1]['min_distance']:.3f}@{rollouts[-1]['min_distance_step']}", flush=True)

    # 記事の図。Stackの最初の観測、指示の入れ替え、BitVLAの出力で動かした結果
    figures: list[str] = []
    stack = episodes.get("stack")
    if stack is not None:
        step = args.steps[0]
        record = next(r for r in rows if r["task"] == "stack" and r["step"] == step)
        figures.append(str(save_observation_figure(
            stack.observations[step].images, stack.instruction,
            args.images_dir / "real_data_stack_input.png", state=stack.observations[step].state,
        )))
        figures.append(str(save_action_chunk_figure(
            np.asarray(record["actions_mapped"], dtype=np.float32),
            args.images_dir / "real_data_stack_action_chunk.png",
            reference=np.asarray(record["reference"], dtype=np.float32),
            title=f"stack step {step}: {stack.instruction}",
        )))
    for task in args.tasks:
        entry = next(s for s in swaps if s["task"] == task and s["step"] == args.swap_steps[0])
        figures.append(str(save_action_chunk_figure(
            np.asarray(entry["swapped_actions"], dtype=np.float32),
            args.images_dir / f"real_data_instruction_swap_{task}.png",
            reference=np.asarray(entry["original_actions"], dtype=np.float32),
            title=f"{task} step {entry['step']}: same observation, two instructions",
            labels=("swapped instruction", "original instruction"),
        )))
    first = args.rollout_seeds[0]
    libero, default = model_rollouts["libero", first], model_rollouts["default", first]
    scripted = scripted_rollouts["libero", first]
    frame_steps = [s for s in FRAME_STEPS if s < libero.num_steps]
    figures.append(str(save_frames_figure(
        [(label, [episode.observations[s].images["full_image"] for s in frame_steps])
         for label, episode in (("BitVLA (LIBERO layout)", libero), ("scripted (LIBERO layout)", scripted),
                                ("BitVLA (robosuite default)", default))],
        frame_steps, args.images_dir / "real_data_rollout_frames.png",
        title=f'lift seed {first}: "{TASKS["lift"].instruction}"',
    )))
    names = {"libero": "LIBERO layout", "default": "robosuite default"}
    figures.append(str(save_distance_figure(
        {f"{names[layout]} seed {seed}": episode.distance for (layout, seed), episode in model_rollouts.items()},
        args.images_dir / "real_data_rollout_distance.png",
        title="lift: distance between gripper and cube with BitVLA",
    )))

    print("\n## スクリプトの行動との差\n")
    print(markdown_table(
        ["タスク", "ステップ", "手先の行動の平均絶対誤差", "グリッパの開閉の一致率", "移動方向のコサイン類似度"],
        [[r["task"], r["step"], f"{r['metrics']['eef_l1']:.3f}",
          f"{r['metrics']['gripper_agreement']:.2f}",
          f"{r['metrics']['direction_cosine']:.3f}"] for r in rows],
    ))
    print("\n## 指示を入れ替えたときの行動の差\n")
    print(markdown_table(
        ["観測", "ステップ", "出力の平均絶対差", "出力の最大絶対差"],
        [[e["task"], e["step"], f"{e['mean_abs_delta']:.4f}", f"{e['max_abs_delta']:.4f}"] for e in swaps],
    ))
    print("\n## 指示入れ替え後の1ステップ目\n")
    rows_swap = []
    for task in args.tasks:
        entry = next(s for s in swaps if s["task"] == task and s["step"] == args.swap_steps[0])
        rows_swap.append([f"{task} / 元の指示", *[f"{v:+.3f}" for v in entry["original_actions"][0]]])
        rows_swap.append([f"{task} / 別タスクの指示", *[f"{v:+.3f}" for v in entry["swapped_actions"][0]]])
    print(markdown_table(["観測と指示", *ACTION_DIM_NAMES], rows_swap))
    print("\n## BitVLAの出力で動かした結果（Lift、160ステップ）\n")
    print(markdown_table(
        ["配置", "seed", "持ち上げ", "立方体の上昇", "開始時の距離", "最小の距離", "最小になったステップ", "最初にグリッパを閉じたステップ",
         "スクリプトの上昇"],
        [[r["layout"], r["seed"], "成功" if r["success"] else "失敗", f"{r['object_rise'] * 100:.1f} cm",
          f"{r['start_distance'] * 100:.1f} cm", f"{r['min_distance'] * 100:.1f} cm", r["min_distance_step"],
          r["first_close_step"] if r["first_close_step"] is not None else "なし",
          f"{r['scripted_object_rise'] * 100:.1f} cm"] for r in rollouts],
    ))

    payload = {"rows": rows, "instruction_swap": swaps, "rollouts": rollouts, "figures": figures}
    (args.exp_dir / "real_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.exp_dir / 'real_data.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
