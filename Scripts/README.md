# Scripts

TempoPFN (NeurIPS 2026) をCPUで動かすための実験コードです。実測値と考察は記事側（[../docs/TempoPFN.md](../docs/TempoPFN.md)）にあります。

## 環境構築

公開実装が import する triton には macOS 向けのパッケージがないため、Linux で動かします。macOS では Docker（colima など）の Linux コンテナを使います。`Dockerfile` は Python 3.12 に CPU 専用の torch と必要なパッケージを入れます。

```bash
git clone --depth 1 https://github.com/automl/TempoPFN.git Scripts/upstream/TempoPFN   # 公開実装（TEMPOPFN_DIR で別の場所を指定可）
docker build -t tempopfn-cpu Scripts
docker run --rm -it -v "$PWD":/work -v ~/.cache/huggingface:/root/.cache/huggingface tempopfn-cpu bash
```

Linux で直接動かす場合は、Python 3.12 の仮想環境に次を入れます。

```bash
cd Scripts
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
pip install -r requirements-api.txt   # APIを動かす場合
```

学習済み重み（`models/checkpoint_38M.pth`、約499MB）は初回実行時に Hugging Face から自動で取得します。取得済みのファイルを使う場合は `TEMPOPFN_CHECKPOINT` に絶対パスを指定してください。

## 実行

いずれも `Scripts/` を作業ディレクトリにして実行します。コンテナでは `PYTHONPATH=.` を設定済みです。

```bash
PYTHONPATH=. python demo.py        # 動作実験：公開実装の正弦波
PYTHONPATH=. python benchmark.py   # メモリ、推論速度：コンテキスト長スイープ
PYTHONPATH=. python real_data.py   # 動作実験：気温と国債利回りのゼロショット予測
PYTHONPATH=. python -m pytest src/tests -q
```

| スクリプト | 記事第3部の節 | 主なオプション |
|---|---|---|
| `demo.py` | 環境構築と実装、動作実験「公開実装の正弦波」 | `--total_length` `--horizon` `--threads` |
| `benchmark.py` | メモリ、推論速度 | `--contexts` `--horizon` `--repeats` `--representative` |
| `real_data.py` | 動作実験「気温と国債利回り」「開始日を変えた40回の予測」 | `--yield_context` `--rolling_origins` `--rolling_stride` |

各スクリプトは `exp/` に入力CSV・出力CSV・集計表を、`../docs/images/` に記事へ載せる図を書き出します。

## src/ の構成

| フォルダ | ファイル | 使うフォルダ |
|---|---|---|
| `src/schemas/` | `common.py`（`InferenceParams` / `ForecastResult` / `Forecaster`）、`experiment.py`（`RunConfig` / `RunResult`）、`contract.py`（API契約） | なし |
| `src/dataset/` | `loader.py`（系列の取得と分割） | `schemas` |
| `src/model/` | `cpu_backend.py`（Tritonカーネルの差し替え）、`network.py`（構築と重み）、`preprocess.py`、`pipeline.py`、`postprocess.py` | `schemas` |
| `src/evaluation/` | `metrics.py`（MAE / MASE / WQL / 予測の範囲に含まれた割合）、`evaluator.py`（計測と、開始日を変えた繰り返し予測） | `schemas` |
| `src/reporting/` | `figures.py`、`tables.py`、`encode.py` | なし |
| `src/api/` | `app.py`、`deps.py`、`routers/` | 上記すべて |
| `src/tests/` | pytest | 上記すべて |

別のモデルに差し替えるときは `src/model/` と `src/api/deps.py` の `get_pipeline()`（実体は `src/model/pipeline.py` の `build_pipeline()`）を書き換えます。

公開実装も `src` という同名のトップレベルパッケージを使い、自分自身を絶対importします。`Scripts/src/__init__.py` が公開実装の `src` ディレクトリを `__path__` に追加しているため、`src.models` と `src.data` は公開実装、`src.model` や `src.dataset` などはこのリポジトリから解決されます。2つの `src` はサブパッケージ名で分かれます。

## API

```bash
PYTHONPATH=. uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

| エンドポイント | 使うフォルダ | モデル |
|---|---|---|
| `GET /health` | — | 要 |
| `POST /normalize` | `dataset` | 不要 |
| `POST /preprocess` | `model/preprocess` | 要 |
| `POST /infer` | `model/pipeline` | 要 |
| `POST /visualize` | `reporting` | 要 |

```bash
python - <<'PY' > /tmp/payload.json
import json, math
print(json.dumps({"values": [math.sin(2*math.pi*i/24) for i in range(192)],
                  "params": {"horizon": 12, "context_length": 128, "frequency": "H"}}))
PY

curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/infer -H 'content-type: application/json' --data @/tmp/payload.json
curl -s -X POST http://127.0.0.1:8000/visualize -H 'content-type: application/json' \
     --data @/tmp/payload.json -o forecast.png   # 画像サイズは X-Width / X-Height ヘッダ
```

## data/ と exp/

自作データの生成器は `src/dataset/loader.py` の `make_sine_series()` にあり、入力は実行時に生成するため `data/` ディレクトリは設けません。実データは実行時に取得し、キャッシュ先は `TSF_DATA_CACHE`（既定 `/tmp/tsf_data_cache`）です。`exp/` は生成物で、gitignore しています。

## 環境変数

| 変数 | 既定値 | 用途 |
|---|---|---|
| `TEMPOPFN_DIR` | `Scripts/upstream/TempoPFN` | 公開実装の場所 |
| `TEMPOPFN_CHECKPOINT` | （未設定） | 学習済み重みのパス。未設定ならHugging Faceから取得 |
| `TSF_DATA_CACHE` | `/tmp/tsf_data_cache` | 実データのキャッシュ先 |
| `TSF_THREADS` | `4` | APIが使うtorchスレッド数 |

## ライセンス

- 公開実装 [automl/TempoPFN](https://github.com/automl/TempoPFN)：Apache License 2.0。学習済み重み（[AutoML-org/TempoPFN](https://huggingface.co/AutoML-org/TempoPFN)）も Apache 2.0 です。
- CPUフォールバックが呼ぶ `naive_recurrent_gated_delta_product` は [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）の参照実装です。
- 実験に使った実データは、米国政府の著作物で、利用の制限はありません。
  - 気温：NOAA の [GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)、シアトル・タコマ国際空港（`USW00024233`）の日最高・最低気温、2020〜2025年
  - 国債利回り：米国財務省の [Daily Treasury Par Yield Curve Rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve) の10年物、2022〜2024年
