# ロボット制御を1ビットで動かすBitVLA

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation |
| 著者所属 | 中国科学院計算技術研究所、中国科学院大学 |
| 学会 | CoRL 2026（Spotlight） |
| リンク | https://arxiv.org/abs/2506.07530 |

VLA（画像と言語の指示からロボットの行動を出力するモデル）の重みを1.58ビットにした論文です。公開されたチェックポイントを、4コアのCPUで推論しました。

## 3行まとめ

- **背景と課題：** 7.5Bから8.5B規模のVLAは、推論に15GBから17GBのメモリーが必要で、ロボットに搭載する機器の容量を超えます。
- **提案手法と成果：** 言語モデルと視覚エンコーダーの重みを1.58ビットで学習しました。LIBEROの平均成功率は96.0%で、全精度のOpenVLA-OFTは97.1%です。メモリーは11.0分の1の1.4GBです。
- **対象読者：** メモリー4GBのGPUや4コアのCPUで、VLAを推論したい方向けです。

## 第1部：落合フォーマット

### 技術名

BitVLAです。2025年6月にarXivで公開された、CoRL 2026の採択論文です。VLAの重みを1.58ビットで学習し、メモリーを1.4GBに減らす手法です。

### 何がすごいのか

| 項目 | OpenVLA-OFT | BitVLA |
|---|---|---|
| パラメーター数と重みの精度 | 7.7B、全精度 | 3.0B、1.58ビット |
| メモリー | 15.4GB | 1.4GB |
| LIBEROの平均成功率 | 97.1% | 96.0% |

学習後のモデルを量子化する方法と違い、重みを -1、0、+1の値に制約して学習します。

### 技術のキモ

言語モデルは、1.58ビットで事前学習されたBitNet b1.58 2B4Tです。視覚エンコーダーのSigLIP-Lは、Quantize-then-Distillで1.58ビットに圧縮します。全精度のモデルを教師にして、各層の出力を教師に近づける損失を加える方法です。

### 何に使えるのか

メモリーが4GBのRTX 3050 Ti Laptop GPUなど、一般向けのGPUでのVLAの推論に使えます。

## 第2部：論文解説

### 背景

VLAは、画像と言語の指示からロボットの制御信号を出力するモデルです。7.5Bから8.5Bの規模が多く、推論に15GBから17GBのメモリーが必要です。学習後の重みを量子化するとメモリーは減りますが、精度が下がり、キャリブレーションも必要です。

### 目的

重みを1.58ビットで学習し、全精度のVLAに近い成功率を、ロボットに搭載する機器のメモリーで達成することです。

### 既存技術

| 方法 | 代表例 | 特徴 |
|---|---|---|
| 小さい視覚言語モデルを基にする | TinyVLA、NORA、SmolVLA | パラメーター数を減らし、行動の出力方法や学習データを改良する |
| 学習後に量子化する | bitsandbytesによるINT8、INT4 | 学習済みのモデルに適用する |
| 言語モデルを1.58ビットで学習する | BitNet b1.58 | 文章の生成が対象 |

### 提案技術

学習量が50億トークンのAblationでは、各層の出力を教師に近づける損失を外すと、視覚言語ベンチマーク5つの平均が50.8%から42.4%に下がります。

```mermaid
flowchart LR
    IMG["画像 224×224<br/>1枚あたり256トークン"] --> VIS["視覚 SigLIP-L<br/>重み1.58ビット、活性値INT8"]
    VIS --> CON["プロジェクター 2層MLP<br/>全精度"]
    CON --> LLM["言語 BitNet b1.58 2B4T<br/>重み1.58ビット、活性値INT8"]
    TXT["タスクの指示"] --> LLM
    PRO["手先の位置と指の開き"] --> LLM
    LLM --> ACT["行動ヘッド<br/>全精度"]
    ACT --> OUT["8ステップの行動"]
```

線形層の重みは、絶対値の平均で割ってから -1、0、+1に丸めます。活性値は、トークンごとの最大の絶対値で割ってINT8にします。行列積のあとに、割った2つの値を掛けます。プロジェクターと行動ヘッドはパラメーターが少ないため、全精度で計算します。

学習は、視覚言語、視覚エンコーダーの圧縮、ロボットの順です。

```mermaid
flowchart LR
    A["手順1：視覚言語の学習<br/>言語は1.58ビット、視覚は全精度"] --> B["手順2：Quantize-then-Distill<br/>視覚エンコーダーを1.58ビットに圧縮"]
    B --> C["手順3：ロボットの学習<br/>約100万件で事前学習し、対象のタスクで微調整"]
```

手順2では、視覚エンコーダーの重みを更新し、言語モデルとプロジェクターの重みは固定します。圧縮後の出力を教師に近づけるため、手順1で学習した画像と言語の対応を、圧縮後も利用できます。

```mermaid
flowchart LR
    T["教師：全精度の視覚エンコーダー<br/>固定"] -- 各層の出力 --> E["二乗誤差<br/>係数0.1"]
    S["生徒：1.58ビットの視覚エンコーダー<br/>教師の重みで初期化"] -- 各層の出力 --> E
    S --> LM["回答の文章を予測する損失"]
    E --> U["生徒の重みを更新"]
    LM --> U
```

微調整ではOpenVLA-OFTと同じく、数ステップの行動を1回の計算で出力します。AttentionはBitNetと同じく、前にあるトークンを参照します。OpenVLA-OFTのようにすべてのトークンを互いに参照させると、実機の成功率が下がります。

### 実験

LIBEROは、机の上の物体を動かすシミュレーションのベンチマークです。外部と手首のカメラ画像、手先の状態を入力し、8ステップの行動を出力します。成功率は4つのタスク群の平均です。

| モデル | パラメーター数 | メモリー | 成功率 |
|---|---|---|---|
| OpenVLA-OFT | 7.7B | 15.4GB | 97.1% |
| OpenVLA-OFT、INT4に量子化 | 7.7B | 4.7GB | 96.9% |
| BitVLA | 3.0B | 1.4GB | 96.0% |
| BitVLA、ロボットの事前学習なし | 3.0B | 1.4GB | 94.8% |
| π0 | 3.5B | 7.0GB | 94.2% |
| SmolVLA | 2.3B | 4.6GB | 88.8% |
| OpenVLA、INT4に量子化 | 7.5B | 4.4GB | 72.7% |

複数の作業を続けて行うLIBERO-Longの成功率は、事前学習ありで92.8%、なしで87.6%です。

速度は、A100で画像3枚から25ステップの行動を100回出力し、時間を平均した値です。

| モデル | 1回の時間 | 1秒あたりの行動数 |
|---|---|---|
| BitVLA | 73ms | 341.1 |
| π0 | 86ms | 291.6 |
| Diffusion Policy | 90ms | 267.4 |
| OpenVLA-OFT+ | 321ms | 77.9 |

実機の評価は、7自由度のFranka Emikaによる3つのタスクです。タスクごとに50回の操作データで微調整し、BitVLAの成功率は3つともπ0を上回ります。

視覚エンコーダーの圧縮は、視覚言語ベンチマーク5つで評価しています。

| 視覚エンコーダー | 学習量 | 教師に近づける損失 | 平均 | メモリー |
|---|---|---|---|---|
| 全精度 | 圧縮なし | 圧縮なし | 53.0% | 0.8GB |
| 1.58ビット | 100億トークン | あり | 51.5% | 0.1GB |
| 1.58ビット | 50億トークン | あり | 50.8% | 0.1GB |
| 1.58ビット | 50億トークン | なし | 42.4% | 0.1GB |

## 第3部：動かしてみた

公開されているI2S形式のGGUFを、C++の推論エンジンrobot.cppで推論しました。LIBERO-Spatialで微調整した、ロボットの事前学習なしのチェックポイントです。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| CPU、メモリー、GPU | Intel Core i5-8259U 2.30GHzの4コア、16GB、GPUなし |
| OSとPython | macOS 15.7.7、Python 3.11.14 |
| コンパイラーとCMake | Apple clang 17.0.0、CMake 4.2.3 |
| 主なライブラリ | robot.cpp bca8f9a、robosuite 1.5.2、MuJoCo 3.3.0、numpy 1.26.4 |

```bash
# このリポジトリを取得し、Python 3.11とcmakeの環境を作る。numbaはconda-forgeから入れる
git clone https://github.com/tatzo-lab/Research-BitVLA.git
cd Research-BitVLA
conda create -y -n bitvla -c conda-forge python=3.11 cmake numba
conda activate bitvla
# 直下にrobot.cppをコミットを固定してクローンし、I2Sの重みを読むパッチを当てて、CPU用のmodel-serverをビルドする
git clone https://github.com/Robot-cpp/robot.cpp.git
git -C robot.cpp checkout bca8f9a9202fe1f2677161bf22c9c3f78ff4b9db
git -C robot.cpp submodule update --init --recursive third_party/llama.cpp
(cd robot.cpp && ./tools/apply_patches.sh)
cmake -S robot.cpp -B robot.cpp/build_mac_cpu \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_BLAS=OFF \
  -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF \
  -DROBOT_CPP_BUILD_ROBOT_SERVER=ON
cmake --build robot.cpp/build_mac_cpu --target model-server -j4
# 依存パッケージを入れ、重み（計1.44GB）をrobot.cpp/ckpt/ に取得する。macOSでのMuJoCoの描画方式はcgl
pip install -r Scripts/requirements.txt
cd Scripts && export PYTHONPATH=. MUJOCO_GL=cgl
python download.py
```

起動したmodel-serverは、カメラ画像2枚、手先の状態、タスクの指示から、8ステップの行動を出力します。

```python
from src.dataset.simulator import ground_truth_chunk, run_policy, scripted_episode
from src.evaluation.metrics import map_gripper_to_sim, summarize
from src.model.network import ModelServer, resolve_paths
from src.model.pipeline import BitVlaPipeline
from src.model.postprocess import binarize_gripper
from src.schemas.common import CHUNK_SIZE, InferParams

# 赤い立方体を持ち上げるLiftを、立方体の位置をもとに動くスクリプトで実行し、観測と行動を記録する
# 開始後はLIBEROの評価手順と同じく、グリッパを開いて10ステップ待ってから最初の観測を記録する
episode = scripted_episode("lift", seed=0)
observation = episode.observations[0]
reference = ground_truth_chunk(episode.actions, 0, CHUNK_SIZE)

paths = resolve_paths()
with ModelServer(paths=paths, params=InferParams(threads=4)):
    pipeline = BitVlaPipeline(client_module_dir=paths.client_module_dir)

    # 最初の観測から8ステップ×7次元の行動を出力する
    # グリッパの値は、式1 - 2 × 生の値で、環境の値（-1が開、+1が閉）に変換する
    raw = pipeline.predict(observation, num_images=2).actions
    print(raw.shape, map_gripper_to_sim(raw)[0].round(3))
    print({k: round(v, 3) for k, v in summarize(raw, reference).items()})
    # (8, 7) [ 0.435 -0.107  0.124  0.004 -0.053 -0.002 -0.741]
    # {'chunk_l1': 0.33, 'eef_l1': 0.314, 'gripper_l1': 0.423, 'gripper_agreement': 1.0, 'direction_cosine': 0.498}

    # 8ステップを続けて実行し、次の観測で再び推論する。グリッパは-1か+1にして環境に渡す
    policy = lambda obs, _raw, _t: binarize_gripper(map_gripper_to_sim(pipeline.predict(obs, num_images=2).actions))
    rollout = run_policy("lift", 0, policy)
    print(rollout.success, f"{rollout.distance[0] * 100:.1f}cm -> {rollout.distance.min() * 100:.1f}cm")
    # False 33.6cm -> 14.9cm
```

### 動作実験

入力は、シミュレーターのrobosuite（MIT）にある2つのタスクの観測です。

| タスク | 内容 |
|---|---|
| Lift | 赤い立方体を持ち上げる |
| Stack | 赤い立方体を緑の立方体の上に置く |

カメラの位置、机の高さ、腕の初期姿勢は、微調整のデータと同じLIBERO（MIT）の値です。BitVLAの出力を、立方体の位置をもとに動くスクリプトの行動と比較しました。スクリプトは、どちらのタスクも成功します。

Liftの最初の観測を入力すると、8ステップ×7次元の行動を出力しました。

![Liftの最初の観測](images/demo_input.png)

![Liftの最初の観測から出力した行動](images/demo_action_chunk.png)

前後の移動量dxとグリッパの値は、スクリプトと符号が一致しました。上下の移動量dzは、スクリプトが -1.00〜-0.76、BitVLAが +0.10〜+0.14です。

Stackの最初の観測も入力しました。

![Stackの最初の観測](images/real_data_stack_input.png)

![Stackの最初の観測から出力した行動](images/real_data_stack_action_chunk.png)

スクリプトで動かしたときの4時点の観測をBitVLAに入力し、出力をスクリプトの行動と比較しました。50ステップ目は下降中、100ステップ目と150ステップ目は立方体をつかんだあとです。

| タスク | ステップ | 手先の行動の平均絶対誤差 | グリッパの開閉の一致率 | 移動方向のコサイン類似度 |
|---|---|---|---|---|
| Lift | 0 | 0.314 | 1.00 | 0.498 |
| Lift | 50 | 0.076 | 0.00 | 0.057 |
| Lift | 100 | 0.158 | 0.50 | -0.240 |
| Lift | 150 | 0.156 | 0.25 | -0.730 |
| Stack | 0 | 0.262 | 1.00 | 0.665 |
| Stack | 50 | 0.115 | 0.50 | -0.094 |
| Stack | 100 | 0.253 | 1.00 | -0.050 |
| Stack | 150 | 0.110 | 1.00 | -0.582 |

移動方向のコサイン類似度は、最初の観測で正の値、立方体をつかんだあとの観測で負の値です。

同じ観測で、指示をもう一方のタスクの文に入れ替え、元の出力との差を計算しました。

| 観測 | ステップ | 出力の平均絶対差 | 出力の最大絶対差 |
|---|---|---|---|
| Lift | 0 | 0.036 | 0.244 |
| Lift | 50 | 0.021 | 0.111 |
| Lift | 100 | 0.073 | 0.546 |
| Stack | 0 | 0.034 | 0.131 |
| Stack | 50 | 0.041 | 0.191 |
| Stack | 100 | 0.027 | 0.154 |

![Liftの観測で指示を入れ替えたときの行動](images/real_data_instruction_swap_lift.png)

![Stackの観測で指示を入れ替えたときの行動](images/real_data_instruction_swap_stack.png)

BitVLAの出力で、Liftを160ステップ動かしました。カメラ、机、腕の配置は、LIBEROに合わせたものとrobosuiteの既定の2つです。図は上から、LIBEROに合わせた配置のBitVLA、同じ配置のスクリプト、既定の配置のBitVLAです。

![BitVLAとスクリプトで動かしたときのカメラ画像](images/real_data_rollout_frames.png)

![手先と立方体の距離](images/real_data_rollout_distance.png)

| 配置 | seed | 持ち上げ | 開始時の距離 | 最小の距離 | 最初にグリッパを閉じたステップ |
|---|---|---|---|---|---|
| LIBERO | 0 | 失敗 | 33.6cm | 14.9cm | 47 |
| LIBERO | 1 | 失敗 | 35.0cm | 16.3cm | 30 |
| LIBERO | 2 | 失敗 | 34.1cm | 16.8cm | 29 |
| 既定 | 0 | 失敗 | 22.5cm | 18.6cm | 7 |
| 既定 | 1 | 失敗 | 23.6cm | 18.9cm | 7 |
| 既定 | 2 | 失敗 | 22.8cm | 20.6cm | 13 |

手先と立方体の距離は、LIBEROに合わせた配置で17〜19cm、既定の配置で2〜5cm縮まりました。どちらも、立方体に届く前にグリッパを閉じています。

### メモリー

| 項目 | サイズ |
|---|---|
| 言語 bitvla-llm-i2s.gguf | 1187.3MB |
| 視覚 bitvla-vision-i2s.gguf | 121.5MB |
| 手先の状態 bitvla-proprio-i2s.gguf | 13.2MB |
| 行動 bitvla-action-i2s.gguf | 118.2MB |
| 重みの合計 | 1440.2MB |
| ピークRSS、画像1枚 | 1592MB |
| ピークRSS、画像2枚 | 1645MB |

ピークRSSはmodel-serverの値で、推論速度と同じ条件で測定しました。スレッド数を1、2、4に変えたときの差は1MB以内です。

### 推論速度

入力はすべての条件で同じで、Liftのseed 0をスクリプトで40ステップ動かした時点の観測です。

![推論速度を測定した入力](images/benchmark_input.png)

![同じ入力から出力した行動](images/benchmark_action_chunk.png)

条件ごとにモデルを読み込み直し、ウォームアップ1回のあとに2回測定した中央値です。合計は、8ステップの行動を1回出力する時間です。

| スレッド | 画像 | 合計 | 視覚エンコーダー | 言語モデル |
|---|---|---|---|---|
| 1 | 1枚 | 22.5秒 | 3.6秒 | 18.8秒 |
| 1 | 2枚 | 41.2秒 | 7.4秒 | 33.7秒 |
| 2 | 1枚 | 13.7秒 | 2.1秒 | 11.6秒 |
| 2 | 2枚 | 24.5秒 | 4.2秒 | 20.3秒 |
| 4 | 1枚 | 7.8秒 | 1.3秒 | 6.5秒 |
| 4 | 2枚 | 14.4秒 | 2.6秒 | 11.8秒 |

![条件ごとの処理時間の内訳](images/benchmark_latency.png)

図のt1_img2は、1スレッドで画像2枚の条件です。2回の測定の差は、6条件とも2.4秒以内です。

## まとめ

- **背景と課題：** 7.5Bから8.5B規模のVLAは、推論に15GBから17GBのメモリーが必要で、ロボットに搭載する機器の容量を超えます。
- **提案手法と成果：** 言語モデルと視覚エンコーダーの重みを1.58ビットで学習しました。LIBEROの平均成功率は96.0%で、全精度のOpenVLA-OFTは97.1%です。メモリーは11.0分の1の1.4GBです。
- **対象読者：** メモリー4GBのGPUや4コアのCPUで、VLAを推論したい方向けです。

## 参考資料

- Wang et al., "BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation", arXiv:2506.07530, 2025年6月, https://arxiv.org/abs/2506.07530
- 公式実装 ustcwhy/BitVLA（MIT）, https://github.com/ustcwhy/BitVLA
- 推論の実装 Robot-cpp/robot.cpp（Apache-2.0）, https://github.com/Robot-cpp/robot.cpp
- 重み robotcpp/bitvla-libero-spatial-i2s（MIT）, https://huggingface.co/robotcpp/bitvla-libero-spatial-i2s
- robosuite（MIT）, https://github.com/ARISE-Initiative/robosuite
- LIBERO（MIT）, https://github.com/Lifelong-Robot-Learning/LIBERO
- MuJoCo（Apache-2.0）, https://github.com/google-deepmind/mujoco
