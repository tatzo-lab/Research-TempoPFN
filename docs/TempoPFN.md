# 時系列をゼロショットで予測するTempoPFN

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting |
| 著者所属 | AutoML Freiburg グループ（Vladyslav Moroshan、Julien Siems、Arber Zela、Timur Carstensen、Frank Hutter） |
| 学会 | NeurIPS 2026（poster） |
| リンク | https://arxiv.org/abs/2510.25502 |

TempoPFNを解説し、公開されている38Mの重みをCPU環境で動かして、正弦波・気温・国債利回りを予測します。

## 3行まとめ

- **背景と課題：** 時系列のゼロショット予測（予測したいデータで学習せずに先を予測すること）では、多くのモデルが実データで事前学習します。そのため、評価用のデータが学習データに混ざっている可能性があります。合成データで学習すれば混ざりませんが、先行するTabPFN-TSは合成データを公開しておらず、学習を再現できません。
- **提案手法と成果：** 合成データ約1000万本だけで線形RNNを学習し、そのデータを作るコードも公開しました。評価用データ集Gift-Evalでの予測の誤差（CRPS）は0.537で、実データで学習したモデルに並びます。
- **対象読者：** 時系列の予測を、モデルを学習せずに、CPU 4コア・メモリ2GBの環境で試したい方向けです。

## 第1部：落合フォーマット

**技術名：** TempoPFNです。予測したいデータで学習せずに、1種類の値の時系列（単変量時系列）の先を予測します。論文は2025年10月にarXivで公開され、NeurIPS 2026に採択されました。

**何がすごいのか：** 合成データだけで学習し、実データで学習したモデルに並ぶ精度を出したことです。評価用データ集Gift-EvalのCRPS（予測の誤差で、小さいほど良い）は0.537で、実データで学習したChronos Bolt Bの0.574やYingLong 50mの0.567を下回ります。さらに、評価用のデータが学習に混ざらず、合成データを作るコードも公開されているので、学習を再現できます。

**技術のキモ：** 過去の情報を「状態」として持ち、時刻ごとに更新する線形RNNを使います。さらに、ある層の最後の状態を、次の層の最初の状態に加えます（state weaving）。これにより、次の層は、系列全体の情報を持った状態で計算を始められます。

**何に使えるのか：** 需要予測や設備監視など、1つの値の推移を予測する場面で使えます。過去の値を渡すだけで予測でき、対象ごとに学習する必要がありません。そのため、データが少ない立ち上げ期にも、予測したい商品や設備が多いときにも使えます。

## 第2部：論文解説

### 背景

実データで学習するモデルは、評価用のデータが学習に混ざる可能性があります。合成データなら混ざりませんが、これまでの手法は精度と再現性に課題がありました。

### 目的

合成データだけで学習し、実データで学習したモデルに並ぶ精度を出すことです。あわせて、合成データを作るコードと学習コードを公開し、誰でも学習を再現できるようにします。

### 既存技術

関連する手法を、モデルの構造（上の2行）と学習に使うデータ（下の2行）に分けて整理します。

| 系統 | 手法 | 構成と論文の指摘 |
|---|---|---|
| 線形RNN（対角） | Mamba、GLA、mLSTM | 状態遷移が対角行列。速く、表現力が低い |
| 線形RNN（対角＋ランク1） | DeltaNet、RWKV-7 | トークンとチャネルを混ぜる |
| 実データで学習 | Chronos Bolt、TimesFM 2.0、YingLong、Toto、TiRex | 評価データと学習データが重なる可能性がある |
| 合成データで学習 | ForecastPFN、TabPFN-TS | TabPFN-TSは合成データが非公開 |

### 提案技術

TempoPFNは、過去の値と時刻の特徴を線形RNNに入力し、先の値を9つの分位点（予測の幅を表す値）で一度に出力します。次の図は、その流れです。

```mermaid
flowchart LR
  H["履歴の値<br>線形射影"] --> E["履歴のトークン<br>値＋時間特徴"]
  T["時間特徴<br>GluonTS形式"] --> E
  T --> F["未来側のトークン<br>時間特徴"]
  E --> L["GatedDeltaProduct 10層<br>512次元・ヘッド4"]
  F --> L
  L -->|"state weaving<br>最終状態を次の層の初期状態へ"| L
  L --> Q["線形ヘッド<br>9分位点"]
```

それぞれの要素は、次のとおりです。

| 要素 | 内容 |
|---|---|
| 遷移行列 | 忘却ゲートとn_h=4個のHouseholder変換の積。DeltaNetの更新を1トークンあたり4ステップに増やした形で、対角＋ランク4になる |
| state weaving | 層iの最終状態を、層i+1の学習可能な初期状態に加える。パラメータと計算量は同じ |
| 入力 | 1時刻を1トークンにする。欠損値は学習可能なNaN埋め込み |
| 出力 | 予測区間の9分位点を一度に出し、quantile lossで学習する |
| 合成データ | ForecastPFN、KernelSynth、ガウス過程、CauKer、SDE、鋸歯波、スパイク、音声合成由来などの生成器で約1000万本、最大長2048。TS-Mixupなどで変換する |
| 学習 | AdamW、300万イテレーション、GPUあたりバッチ40 |

### 実験

評価には、Gift-Eval（23データセット）、Chronos-ZS（27データセット）、fev-bench（100タスク）を使っています。次の表は、Gift-Evalの全体スコアの抜粋です。CRPSとMASEは、どちらも小さいほど良い誤差の指標です。TempoPFNはCRPSが6位、MASEが5位でした。

| モデル | 事前学習データ | CRPS | MASE |
|---|---|---|---|
| TempoPFN | 合成 | 0.537 | 0.797 |
| TabPFN-TS | 合成 | 0.544 | 0.771 |
| TimesFM 2.0 | 実データ | 0.550 | 0.758 |
| YingLong 50m | 実データ | 0.567 | 0.822 |
| Chronos Bolt B | 実データ | 0.574 | 0.808 |

fev-benchのWin Rate（ほかのモデルより誤差が小さかった割合）は60.5%で、TabPFN-TSの58.2%を上回りました。実行時間の中央値は8.57秒です。TabPFN-TSの300.57秒より短く、TiRexの1.4秒より長い結果でした。

要素を1つずつ外して、精度への影響も調べています。学習を50万イテレーションに短縮した比較なので、CRPSは上の表と異なります。SDE（確率微分方程式）で系列を作る生成器を除くと、CRPSが最も悪化します。

| 構成 | CRPS | MASE |
|---|---|---|
| すべて使用 | 0.577 | 0.842 |
| SDE生成器を除く | 0.729 | 記載なし |
| CauKerを除く | 0.656 | 記載なし |
| データの変換を除く | 0.610 | 0.875 |

## 第3部：CPUで動かしてみた

公開実装はGPUを前提にしています。GPU用の計算4か所をPyTorchだけの計算に置き換え、MacBook ProのCPUで動かしました。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| CPU / GPU | Intel Core i5-8259U（MacBook Pro、4コア8スレッド） / なし |
| 仮想マシン | macOS 15.7 上の colima 0.7.1（Ubuntu 24.04、Linux 6.8）。4コアとメモリ8GBを割り当て |
| コンテナ / Python | Debian 13（python:3.12-slim） / 3.12.16 |
| torch / flash-linear-attention / numpy | 2.15.0+cpu / 0.6.0 / 2.5.4 |

```bash
# 1. macOS では、colima で Linux の仮想マシンを起動する
brew install colima docker
colima start --cpu 4 --memory 8

# 2. 公開実装を Scripts/upstream に置き、Docker のイメージを作って起動する
git clone https://github.com/tatzo-lab/Research-TempoPFN.git
cd Research-TempoPFN
git clone --depth 1 https://github.com/automl/TempoPFN.git Scripts/upstream/TempoPFN
docker build -t tempopfn-cpu Scripts
docker run --rm -it -v "$PWD":/work tempopfn-cpu bash

# 3. 重み checkpoint_38M.pth（約499MB）は初回実行時に Hugging Face から取得する

# 4. GPU 用の計算4か所は、src/model/cpu_backend.py が PyTorch だけの計算に置き換える
```

`build_pipeline()` がモデルを準備し、`forecast()` が予測を返します。

```python
import numpy as np
import torch.nn.functional as F
from fla.ops.gated_delta_product.naive import naive_recurrent_gated_delta_product

from src.evaluation import metrics as M
from src.model.network import build_model, ensure_upstream_on_path, num_parameters
from src.model.pipeline import build_pipeline
from src.schemas.common import InferenceParams


def chunk_gated_delta_product_cpu(q, k, v, g, beta, num_householder, scale=None,
                                  initial_state=None, output_final_state=False,
                                  use_qk_l2norm_in_kernel=False, cu_seqlens=None, **_):
    """src/model/cpu_backend.py の置き換え。論文の式(4)、Householder積の再帰。
    initial_state は state weaving が層をまたいで状態を渡す引数。"""
    if use_qk_l2norm_in_kernel:   # カーネル内の L2 正規化を手前で行う
        q = F.normalize(q.float(), p=2.0, dim=-1)
        k = F.normalize(k.float(), p=2.0, dim=-1)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return naive_recurrent_gated_delta_product(
        q=q.float(), k=k.float(), v=v.float(),
        g=None if g is None else g.float(), beta=beta.float(),
        scale=scale, cu_seqlens=cu_seqlens, initial_state=initial_state,
        output_final_state=True, num_householder=num_householder,
    )


def upstream_sine_batch(total_length: int, seed: int) -> np.ndarray:
    """公開実装の正弦波生成器。クイックスタートと同じ系列。"""
    ensure_upstream_on_path()
    from src.synthetic_generation.generator_params import SineWaveGeneratorParams
    from src.synthetic_generation.sine_waves.sine_wave_generator_wrapper import (
        SineWaveGeneratorWrapper,
    )
    params = SineWaveGeneratorParams(global_seed=seed, length=total_length)
    batch = SineWaveGeneratorWrapper(params).generate_batch(batch_size=1, seed=seed)
    return np.asarray(batch.values, dtype=np.float32).reshape(-1)


forecaster = build_pipeline(num_threads=4)
print(f"parameters: {num_parameters(build_model(num_threads=4)) / 1e6:.2f}M")
print("quantiles:", forecaster.quantiles)

series = upstream_sine_batch(total_length=768, seed=42)
history, truth = series[:-128], series[-128:]
forecast = forecaster.forecast(history, InferenceParams(horizon=128, frequency="H"))
median = np.asarray(forecast.median())
print(f"MAE {M.mae(truth, median):.3f} / naive {M.mae(truth, M.naive_last_value(history, 128)):.3f}"
      f" / {forecaster.last_seconds:.1f}s")

# parameters: 41.98M
# quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# MAE 0.389 / naive 1.642 / 4.1s
```

コンテナの `Scripts/` で実行します。`PYTHONPATH=.` は設定済みです。秒数は実行ごとに変化します。

### 動作実験

#### 公開実装の正弦波

まず、公開実装のクイックスタートと同じ正弦波で、入力640ステップから128ステップ先を予測しました。灰色が入力、赤が出力の中央値、水色が予測の範囲（10〜90%）、破線が実測値です。

![正弦波デモの入力と出力](images/demo_sine.png)

| MAE | ナイーブ予測のMAE | MASE | 範囲内の割合 |
|---|---|---|---|
| 0.389 | 1.642 | 0.762 | 0.914 |

予測の誤差（MAE）は0.389です。最後に観測した値を予測値にする「ナイーブ予測」の1.642と比べて、4分の1以下でした。図の水色は、実測値の80%が含まれるように予測した範囲で、実際には91.4%が含まれました。

#### 気温と国債利回り

次に、実データ2つで試しました。1つ目は、シアトル・タコマ国際空港の日次平均気温です（2020〜2025年、NOAA GHCN-Dailyの日最高・最低気温から計算）。2つ目は、米国10年国債の日次利回りです（2022〜2024年、米国財務省が公開）。

| 系列 | コンテキスト/予測長 | 季節長 | MAE | MASE | 季節ナイーブ予測のMASE | ナイーブ予測のMASE | WQL | 範囲内の割合 |
|---|---|---|---|---|---|---|---|---|
| シアトル日次平均気温 | 1024/90 | 365 | 2.282 | 0.706 | 0.789 | 2.192 | 0.186 | 0.867 |
| 米国10年国債利回り | 256/64 | 1 | 0.355 | 6.982 | 9.289 | 9.289 | 0.062 | 0.375 |

季節ナイーブ予測は、1周期前の値を予測値にする方法です。MASEとWQLは予測の誤差を表し、どちらも小さいほど良い指標です。

![気温のゼロショット予測](images/real_temperature.png)

入力1024日（図は直近365日）から90日先を予測しました。秋に気温が下がる変化を予測できていて、実測値の86.7%が水色の範囲に含まれました。

![国債利回りのゼロショット予測](images/real_yield.png)

利回りの中央値は緩やかに上がり、水色の範囲は先の日付ほど広くなります。範囲に含まれた実測値は37.5%でした。

#### 開始日を変えた40回の予測

1回の予測では、選んだ時期によって結果が変わります。そこで、開始日を5日ずつずらして20日先までの予測を40回行い、平均を取りました。「上下の正解率」は、20日後の値が上がるか下がるかを正しく予測できた割合です。

| 系列 | 回数 | 予測長 | MASE | ナイーブ予測のMASE | WQL | 範囲内の割合 | 上下の正解率 |
|---|---|---|---|---|---|---|---|
| シアトル日次平均気温 | 40 | 20 | 0.676 | 0.905 | 0.126 | 0.829 | 0.825 |
| 米国10年国債利回り | 40 | 20 | 2.902 | 2.879 | 0.027 | 0.794 | 0.550 |

上下の正解率は、気温が82.5%、利回りが55%でした。

### メモリ

| 項目 | 値 |
|---|---|
| 重みファイル | 約499MB（optimizerの状態を含む） |
| パラメータ数 | 41,978,201（ファイル名は38M） |
| float32の重み | 約168MB |
| ピークRSS（コンテキスト128〜2048） | 1,080〜1,087MB |

入力の長さを16倍にしても、メモリの使用量（ピークRSS）は7MBしか増えませんでした。線形RNNは、状態のサイズが入力の長さによらず一定だからです。

### 推論速度

入力の長さを変えて、96ステップ先までの予測にかかる時間を測りました。入力はゆるやかに上昇する正弦波で、時間は3回測った中央値です。図は、入力の長さが512のときの予測です。

![計測に使った入力と出力](images/benchmark_representative.png)

| コンテキスト | 予測長 | 中央値（秒） | 3回の幅（秒） | ピークRSS（MB） | MASE |
|---|---|---|---|---|---|
| 128 | 96 | 1.23 | 0.08 | 1080 | 0.778 |
| 256 | 96 | 1.89 | 0.02 | 1081 | 0.523 |
| 512 | 96 | 3.21 | 0.02 | 1082 | 0.408 |
| 1024 | 96 | 6.03 | 0.03 | 1087 | 0.447 |
| 2048 | 96 | 11.67 | 0.07 | 1087 | 0.463 |

![コンテキスト長に対する時間とメモリ](images/benchmark_scaling.png)

### 考察

| 考察 | 根拠 |
|---|---|
| 時間はコンテキスト長にほぼ比例する | 16倍で1.23秒から11.67秒 |
| メモリはコンテキスト長で一定 | 1,080〜1,087MB |
| 周期のある系列で、誤差はナイーブ予測の75% | 気温のMASE 0.676対0.905 |
| 利回りの中央値の誤差は、ナイーブ予測と同程度 | MASE 2.902対2.879 |
| 40回の平均では、予測の範囲に含まれる割合が80%に近い | 利回りで79.4% |

## まとめ

- **背景と課題：** 時系列のゼロショット予測（予測したいデータで学習せずに先を予測すること）では、多くのモデルが実データで事前学習します。そのため、評価用のデータが学習データに混ざっている可能性があります。合成データで学習すれば混ざりませんが、先行するTabPFN-TSは合成データを公開しておらず、学習を再現できません。
- **提案手法と成果：** 合成データ約1000万本だけで線形RNNを学習し、そのデータを作るコードも公開しました。評価用データ集Gift-Evalでの予測の誤差（CRPS）は0.537で、実データで学習したモデルに並びます。
- **対象読者：** 時系列の予測を、モデルを学習せずに、CPU 4コア・メモリ2GBの環境で試したい方向けです。

## 参考資料

- TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting（2025年10月29日） https://arxiv.org/abs/2510.25502
- 公開実装 automl/TempoPFN（Apache License 2.0） https://github.com/automl/TempoPFN
- 学習済み重み AutoML-org/TempoPFN（Apache License 2.0） https://huggingface.co/AutoML-org/TempoPFN
- DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products（2025年） https://arxiv.org/abs/2502.10297
- flash-linear-attention（MIT） https://github.com/fla-org/flash-linear-attention
