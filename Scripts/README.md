# 実験コード

BitVLAのLIBEROチェックポイントをrobot.cpp経由でCPU推論し、時間、メモリー、行動を測定する。入力はrobosuiteのシミュレーションで作る。

## 環境構築

このリポジトリの直下で、順に実行する。robot.cppは直下にクローンし、重みは`robot.cpp/ckpt/`に入る。

```bash
# Python 3.11とcmakeの環境を作る。numbaはconda-forgeから入れる
conda create -y -n bitvla -c conda-forge python=3.11 cmake numba
conda activate bitvla

# robot.cpp（Apache-2.0）をコミットを固定して取得し、パッチを当ててCPU用のmodel-serverをビルドする
git clone https://github.com/Robot-cpp/robot.cpp.git
git -C robot.cpp checkout bca8f9a9202fe1f2677161bf22c9c3f78ff4b9db
git -C robot.cpp submodule update --init --recursive third_party/llama.cpp
(cd robot.cpp && ./tools/apply_patches.sh)
cmake -S robot.cpp -B robot.cpp/build_mac_cpu \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_BLAS=OFF \
  -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF \
  -DROBOT_CPP_BUILD_ROBOT_SERVER=ON
cmake --build robot.cpp/build_mac_cpu --target model-server -j4

# 依存パッケージと重み（GGUF、MIT、計1.44GB）を取得する
pip install -r Scripts/requirements.txt       # 実験（robosuiteとMuJoCoを含む）
pip install -r Scripts/requirements-api.txt   # 配信層とテスト
cd Scripts && export PYTHONPATH=. MUJOCO_GL=cgl
python download.py
```

Linuxでは`build_mac_cpu`を`build_linux_cpu`に、`MUJOCO_GL`を`egl`に変更する。

## 環境変数

| 変数 | 内容 | 既定値 |
|---|---|---|
| `ROBOT_CPP_ROOT` | robot.cppのフォルダー | このリポジトリの直下の`robot.cpp` |
| `BITVLA_GGUF_DIR` | GGUF 4ファイルのフォルダー | `$ROBOT_CPP_ROOT/ckpt/bitvla-libero-spatial-i2s` |
| `MODEL_SERVER_BIN` | model-serverのパス | macOSは`$ROBOT_CPP_ROOT/build_mac_cpu/bin/model-server`、Linuxは`build_linux_cpu` |
| `MUJOCO_GL` | MuJoCoの描画方式。macOSは`cgl`、画面のないLinuxは`egl` | 未設定 |
| `BITVLA_THREADS` | APIが使う推論スレッド数 | `4` |
| `BITVLA_PORT` | APIが起動するmodel-serverのポート | `5555` |
| `BITVLA_SKIP_MODEL` | `1`ならAPIがモデルを読み込まない | 未設定 |

## 実行

`Scripts/`で実行する。

```bash
python demo.py        # Liftの最初の観測を推論し、入出力の図を書き出す
python benchmark.py   # スレッド数と画像の枚数を変えて、時間とピークRSSを測定する
python real_data.py   # LiftとStackでスクリプトの行動と比較し、指示の入れ替えと、BitVLAの出力での動作を試す
python -m pytest src/tests -q
```

| 記事第3部の節 | スクリプト |
|---|---|
| 動作実験 | `demo.py`、`real_data.py` |
| メモリー、推論速度 | `benchmark.py` |

場面の配置は`src/dataset/simulator.py`の`LAYOUTS`で選ぶ。`libero`はLIBEROと同じカメラの位置、机の高さ、腕の初期姿勢、`default`はrobosuiteの既定値。どちらも、開始後にグリッパを開いて10ステップ待ってから最初の観測を記録する。

## 層の構成

```
schemas/   ← 何にも依存しない（common.py / experiment.py / contract.py）
dataset/   → schemas            robosuite の環境、観測の組み立て、スクリプトの行動、JPEG のデコード
model/     → schemas            重みの取得、model-server の起動、前処理・推論・後処理
evaluation/→ schemas            指標と計測（ウォームアップ、繰り返し、ピーク RSS）
reporting/ → 依存なし            図、表、PNG への変換
api/       → 上記すべて          FastAPI による配信
tests/     → 上記すべて
```

別モデルに差し替えるときは`model/`と`api/deps.py`の`build_pipeline()`を書き換える。

## API

```bash
cd Scripts
PYTHONPATH=. uvicorn src.api.app:app --port 8000
```

| エンドポイント | 層 | モデルの読み込み |
|---|---|---|
| `GET /health` | なし | 必要 |
| `POST /normalize` | `dataset` | 不要 |
| `POST /preprocess` | `model/preprocess` | 不要 |
| `POST /infer` | `model/pipeline` | 必要 |
| `POST /visualize` | `reporting` | 不要 |

```bash
curl -s localhost:8000/health | python3 -m json.tool
curl -s -X POST localhost:8000/normalize -F "image=@frame.png" -D - -o normalized.png
curl -s -X POST localhost:8000/preprocess -F "image=@frame.png" -D - -o vision_input.png
curl -s -X POST localhost:8000/infer -H "Content-Type: application/json" -d @observation.json
curl -s -X POST localhost:8000/visualize -H "Content-Type: application/json" \
  -d '{"actions": [[0,0,0,0,0,0,0]], "title": "chunk"}' -o chunk.png
```

画像を返すエンドポイントは`image/png`をそのまま返し、画像の幅と高さを`X-Width` / `X-Height`ヘッダーに入れる。

## data/ とexp/

- 入力はrobosuiteで毎回作る。物体の配置はseedごとに同じなので、`data/`は置かない。
- `exp/`はスクリプトの出力先。生成物なのでコミットしない。記事の図は`docs/images/`に置く。

## ライセンス

| 対象 | ライセンス |
|---|---|
| BitVLAのコードと重み（[ustcwhy/BitVLA](https://github.com/ustcwhy/BitVLA)） | MIT |
| I2S GGUF（[robotcpp/bitvla-libero-spatial-i2s](https://huggingface.co/robotcpp/bitvla-libero-spatial-i2s)） | MIT |
| robot.cpp（[Robot-cpp/robot.cpp](https://github.com/Robot-cpp/robot.cpp)） | Apache-2.0 |
| robosuite（[ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite)） | MIT |
| LIBERO（[Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)）。カメラの位置、机の高さ、腕の初期姿勢の値を参照 | MIT |
| MuJoCo（[google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)） | Apache-2.0 |

記事は[docs/BitVLA.md](../docs/BitVLA.md)にある。
