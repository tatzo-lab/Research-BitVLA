"""シミュレーションで観測と比較用の行動を作る。

robosuite（MIT）のLiftとStackをMuJoCoで動かす。観測はLIBEROの評価手順と同じ形
（256x256の外部カメラと手首カメラ、上下左右を反転、手先の位置・回転・指の開き）にそろえる。
開始後はLIBEROの評価手順と同じく、グリッパを開いて10ステップ待ってから最初の観測を記録する。
比較用の行動は、物体の位置を見て動く簡単なスクリプトで作る。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.schemas.common import ACTION_DIM, IMAGE_ORDER, Observation

#: 観測の画像サイズ
IMAGE_SIZE: int = 256

#: 制御周期（Hz）。LIBEROと同じ20Hz
CONTROL_FREQ: int = 20

#: robosuiteのカメラ名。IMAGE_ORDERと同じ順に並べる
CAMERA_NAMES: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")


#: 開始後に待つステップ数と、そのあいだの行動（静止、グリッパは開）
SETTLE_STEPS: int = 10
SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)

#: 場面の配置。liberoはLIBEROの値（カメラ、机、腕の初期姿勢）、defaultはrobosuiteの既定値
LAYOUTS: tuple[str, ...] = ("libero", "default")
LIBERO_TABLE_SIZE = (1.0, 1.2, 0.05)
LIBERO_TABLE_OFFSET = (0.0, 0.0, 0.90)
LIBERO_CAMERA_POS = (0.6586131746834771, 0.0, 1.6103500240372423)
LIBERO_CAMERA_QUAT = (0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349)
LIBERO_INIT_QPOS = (0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, np.pi / 4)


@dataclass(frozen=True)
class TaskSpec:
    """タスクの指定。"""

    env_name: str
    instruction: str
    horizon: int


#: 使うタスク。指示はLIBEROの書き方（小文字の命令文）に合わせる
TASKS: dict[str, TaskSpec] = {
    "lift": TaskSpec(env_name="Lift", instruction="pick up the red cube", horizon=160),
    "stack": TaskSpec(env_name="Stack", instruction="put the red cube on top of the green cube", horizon=200),
}

#: policy(観測, robosuiteの生の観測, 時刻) -> 行動の列 (k, 7)
Policy = Callable[[Observation, dict, int], np.ndarray]


@dataclass
class Episode:
    """1エピソードの記録。observations[t]を見てactions[t]を実行した。"""

    task: str
    seed: int
    instruction: str
    observations: list[Observation] = field(default_factory=list)
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, ACTION_DIM), dtype=np.float32))
    object_z: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    distance: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    success: bool = False

    @property
    def num_steps(self) -> int:
        return len(self.observations)


def quat_to_axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
    """四元数（x, y, z, w）を回転ベクトルにする。robot.cppのLIBERO評価と同じ式。"""
    quat = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = float(np.sqrt(max(1.0 - w * w, 0.0)))
    if den <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] / den * 2.0 * np.arccos(w)).astype(np.float32)


def to_observation(raw: dict, instruction: str) -> Observation:
    """robosuiteの観測をObservationにする。

    画像はOpenGLの向きで出てくるので、LIBEROの評価手順と同じく上下左右を反転する。
    状態は手先の位置3、回転ベクトル3、指の開き2の8次元。
    """
    images = {
        name: np.ascontiguousarray(np.asarray(raw[f"{camera}_image"], dtype=np.uint8)[::-1, ::-1])
        for name, camera in zip(IMAGE_ORDER, CAMERA_NAMES)
    }
    state = np.concatenate([
        np.asarray(raw["robot0_eef_pos"], dtype=np.float32),
        quat_to_axis_angle(raw["robot0_eef_quat"]),
        np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32),
    ]).astype(np.float32)
    return Observation(images=images, state=state, instruction=instruction)


def make_env(task: str, seed: int):
    """タスクの環境を作る。物体の初期配置はseedで決まる。"""
    import robosuite

    spec = TASKS[task]
    return robosuite.make(
        spec.env_name,
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=list(CAMERA_NAMES),
        camera_heights=IMAGE_SIZE,
        camera_widths=IMAGE_SIZE,
        control_freq=CONTROL_FREQ,
        horizon=spec.horizon + 50,
        seed=seed,
    )


def reset_env(env, layout: str) -> dict:
    """場面を配置し、グリッパを開いて待ったあとの観測を返す。"""
    if layout not in LAYOUTS:
        raise ValueError(f"layout は {LAYOUTS} のどれか: {layout}")
    if layout == "libero":
        env.table_full_size = LIBERO_TABLE_SIZE
        env.table_offset = np.array(LIBERO_TABLE_OFFSET)
        env.placement_initializer = None  # 机の高さに合わせて、物体の配置を作り直させる
        env.robots[0].init_qpos = np.array(LIBERO_INIT_QPOS)
        env.robot_configs[0]["initial_qpos"] = np.array(LIBERO_INIT_QPOS)
    raw = env.reset()
    if layout == "libero":
        camera = env.sim.model.camera_name2id(CAMERA_NAMES[0])
        env.sim.model.cam_pos[camera] = LIBERO_CAMERA_POS
        env.sim.model.cam_quat[camera] = LIBERO_CAMERA_QUAT
    for _ in range(SETTLE_STEPS):
        raw, *_ = env.step(SETTLE_ACTION)
    return raw


def _object_pos(raw: dict) -> np.ndarray:
    return np.asarray(raw["cube_pos" if "cube_pos" in raw else "cubeA_pos"])


def run_policy(
    task: str,
    seed: int,
    policy: Policy,
    max_steps: int | None = None,
    instruction: str | None = None,
    layout: str = "libero",
) -> Episode:
    """policyを環境で動かし、観測と実行した行動を記録する。

    policyが返した行動の列は、途中で観測を更新せずに順に実行する。
    """
    spec = TASKS[task]
    steps = max_steps if max_steps is not None else spec.horizon
    text = instruction if instruction is not None else spec.instruction
    env = make_env(task, seed)
    try:
        raw = reset_env(env, layout)
        episode = Episode(task=task, seed=seed, instruction=text)
        actions: list[np.ndarray] = []
        heights: list[float] = []
        distances: list[float] = []
        while len(actions) < steps:
            chunk = np.atleast_2d(np.asarray(policy(to_observation(raw, text), raw, len(actions)), dtype=np.float32))
            for action in chunk:
                if len(actions) >= steps:
                    break
                episode.observations.append(to_observation(raw, text))
                actions.append(np.clip(action, -1.0, 1.0))
                heights.append(float(_object_pos(raw)[2]))
                distances.append(float(np.linalg.norm(raw["robot0_eef_pos"] - _object_pos(raw))))
                raw, _reward, _done, _info = env.step(actions[-1])
                episode.success = episode.success or bool(env._check_success())
        episode.actions = np.asarray(actions, dtype=np.float32)
        episode.object_z = np.asarray(heights + [_object_pos(raw)[2]], dtype=np.float32)
        episode.distance = np.asarray(distances, dtype=np.float32)
        return episode
    finally:
        env.close()


# ---------------------------------------------------------------- スクリプトの行動


def _toward(current: np.ndarray, target, gain: float = 10.0) -> np.ndarray:
    """目標位置へ向かう移動量。制御器の入力範囲[-1, 1]に収める。"""
    return np.clip(gain * (np.asarray(target, dtype=np.float64) - current), -1.0, 1.0)


def scripted_policy(task: str) -> Policy:
    """物体の位置を見て動くスクリプトの行動。グリッパは -1 = 開、+1 = 閉。"""
    memory: dict[str, float] = {}

    def lift(raw: dict, t: int) -> np.ndarray:
        eef, cube = raw["robot0_eef_pos"], raw["cube_pos"]
        if t == 0:
            memory["z0"] = float(cube[2])
        action = np.zeros(ACTION_DIM)
        if t < 40:
            action[:3], action[6] = _toward(eef, cube + [0, 0, 0.10]), -1
        elif t < 70:
            action[:3], action[6] = _toward(eef, cube), -1
        elif t < 85:
            action[6] = 1
        else:
            action[:3], action[6] = _toward(eef, [eef[0], eef[1], memory["z0"] + 0.20]), 1
        return action

    def stack(raw: dict, t: int) -> np.ndarray:
        eef, cube_a, cube_b = raw["robot0_eef_pos"], raw["cubeA_pos"], raw["cubeB_pos"]
        if t == 0:
            memory["z0"] = float(cube_a[2])
        carry = memory["z0"] + 0.15
        action = np.zeros(ACTION_DIM)
        if t < 40:
            action[:3], action[6] = _toward(eef, cube_a + [0, 0, 0.10]), -1
        elif t < 65:
            action[:3], action[6] = _toward(eef, cube_a), -1
        elif t < 80:
            action[6] = 1
        elif t < 100:
            action[:3], action[6] = _toward(eef, [eef[0], eef[1], carry]), 1
        elif t < 140:
            action[:3], action[6] = _toward(eef, [cube_b[0], cube_b[1], carry]), 1
        elif t < 165:
            action[:3], action[6] = _toward(eef, [cube_b[0], cube_b[1], cube_b[2] + 0.05]), 1
        elif t < 180:
            action[6] = -1
        else:
            action[:3], action[6] = _toward(eef, [eef[0], eef[1], carry]), -1
        return action

    rule = {"lift": lift, "stack": stack}[task]
    return lambda _observation, raw, t: rule(raw, t)


def scripted_episode(task: str, seed: int, layout: str = "libero") -> Episode:
    """スクリプトの行動で1エピソードを動かす。"""
    return run_policy(task, seed, scripted_policy(task), layout=layout)


def ground_truth_chunk(actions: np.ndarray, step: int, chunk_size: int) -> np.ndarray:
    """stepからchunk_size分の比較用の行動。最後のステップを超える分は、最後の行動を繰り返す。"""
    actions = np.asarray(actions, dtype=np.float32)
    end = min(step + chunk_size, actions.shape[0])
    chunk = actions[step:end]
    if chunk.shape[0] < chunk_size:
        pad = np.repeat(chunk[-1:], chunk_size - chunk.shape[0], axis=0)
        chunk = np.concatenate([chunk, pad], axis=0)
    return chunk
