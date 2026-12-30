# Research-BitVLA

- 背景・課題：7.5Bから8.5B規模のVLAは、推論に15GBから17GBのメモリーが必要で、ロボットに搭載する機器の容量を超えます。
- 手法・結果：言語モデルと視覚エンコーダーの重みを1.58ビットで学習しました。LIBEROの平均成功率は96.0%で、全精度のOpenVLA-OFTは97.1%です。メモリーは11.0分の1の1.4GBです。
- 読者対象：メモリー4GBのGPUや4コアのCPUで、VLAを推論したい方向けです。

- [調査ドキュメント](docs/BitVLA.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE)。公開実装を参考にした部分の表示は[NOTICE](NOTICE) |
| `docs/images/`の画像 | robosuite（MIT）で描画した場面と、BitVLA（MIT）の出力のグラフ |

重みと実行環境の取得元は[Scripts/README.md](Scripts/README.md)にあります。
