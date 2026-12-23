# engram-glimmer

DeepSeek-V4.1-Flash の Engram（n-gram ハッシュ表、196.6B 値）を Muse Glimmer 1.5 30B に移植して推論する試み。
表は RAM に載せず、必要な行だけ SSD から読む。

- 実装は DeepSeek 公式の公開仕様（`inference/engram.py`, `inference/model.py`、MIT）に基づく独自実装。
- 先行研究として NemoSand があるが、そのコード・パッチ・学習済みアダプタは使わない。

## 進捗

| Phase | 内容 | 状態 |
|---|---|---|
| 0 | 仕様確認、必要な重みの取得、移植可能性の判定 | 完了（[docs/phase0.md](docs/phase0.md)） |
| 1 | Muse Glimmer のトークン列から DeepSeek の行 ID を求めるブリッジ | 完了（[docs/phase1.md](docs/phase1.md)） |
| 2 | アダプタ（射影とゲート）の学習と評価 | 完了（[docs/phase2.md](docs/phase2.md)） |
| 3 | llama.cpp への統合（C++ のブリッジと SSD リーダ） | 完了（[docs/phase3.md](docs/phase3.md)） |
| 4 | DFlash-2 採択率の計測、長時間運用、常駐サービス化 | 未着手 |
| - | 質問応答ベンチマーク（128 問 × 4 構成） | 完了（[docs/benchmark.md](docs/benchmark.md)） |

## 現在の到達点

- llama.cpp（ブランチ `engram-glimmer`）で、Muse Glimmer の推論中に Engram の表を SSD から引き、アダプタ経由で出力に反映できる。
  表は RAM にもページキャッシュにも載らない。生成速度は 8.2 → 7.9 トークン/秒。
- 効果は小さい。未使用の Wikipedia 記事で損失が 2.096 → 2.074 nats/トークン（約 1.1%）。
  行を入れ替えた表では改善しないので Engram の中身に由来するが、最尤トークンの正解率はほぼ変わらない。
- 質問応答のベンチマーク（HLE-Gold、GPQA-Diamond、MMLU-ProX-JA、AA-Omniscience の計 128 問）では効果を検出できなかった。
  正答率は無改造 46.09%、移植 45.31% で、同じ構成を 2 回走らせたときのばらつきより差が小さい（[docs/benchmark.md](docs/benchmark.md)）。
- 使い方は [docs/phase3.md](docs/phase3.md)、評価の詳細と対照実験は [docs/phase2.md](docs/phase2.md)。

## 構成

| パス | 内容 |
|---|---|
| `src/engram_glimmer/gguf_meta.py` | GGUF ヘッダ読み取り（標準ライブラリのみ） |
| `src/engram_glimmer/ngram_hash.py` | n-gram ハッシュ → 表の行 ID |
| `src/engram_glimmer/bridge.py` | Muse Glimmer のトークン列 → DeepSeek の末尾トークン（窓つき切り直し） |
| `src/engram_glimmer/pipeline.py` | ブリッジ → ハッシュ → SSD 行の通し処理 |
| `src/engram_glimmer/engram_table.py` | 表の行リーダ（O_DIRECT、IQ4_NL / Q8_0 復号、上限付き行キャッシュ） |
| `src/engram_glimmer/donor_engram.py` | DeepSeek の Engram モジュール（wkv、ゲート） |
| `src/engram_glimmer/fp8.py`, `weights.py`, `safetensors_io.py` | 重みの復号と部分取得 |
| `src/engram_glimmer/vocab.py` | 語彙のバイト列比較 |
| `src/engram_glimmer/adapter.py` | アダプタ（値の写像とゲート）、llama.cpp 向けの重み変換 |
| `tools/train_adapter.py`, `eval_adapter.py`, `zero_training_transfer.py` | アダプタの学習と評価（隠れ状態のキャッシュを使い、本体は動かさない） |
| `tools/build_engram_features.py`, `tokenize_corpus.py`, `fetch_corpus.py` | 学習・評価データの作成 |
| `tools/export_adapter_gguf.py` | 学習結果を llama.cpp 用の GGUF に変換 |
| `tools/check_runtime.sh`, `check_runtime.py` | llama.cpp の実行結果を参照実装と突き合わせる |
| `tools/bench/` | 質問応答ベンチマーク（問題の抽出、実行、採点、判定の見直し、集計） |
| `tools/` のその他 | Phase 0・1 の計測・取得・検証スクリプト |
| `patches/llama.cpp/` | llama.cpp への変更（本家 `2cd6e67` に対するパッチ） |

## 使うファイル

| 役割 | パス |
|---|---|
| Engram 表（IQ4_NL、110.6 GB） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file` |
| DeepSeek のメタデータ（先頭シャード） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` |
| DeepSeek 公式の設定・トークナイザ・参照実装 | `~/models/DeepSeek-V4.1-Flash-1214/` |
| DeepSeek の部分取得した重み（約 3 GB） | `~/models/DeepSeek-V4.1-Flash-1214/partial/` |
| Muse Glimmer 本体（Q8_0） | `~/.lmstudio/models/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF/` |
| DeepSeek の語彙だけの GGUF（llama.cpp で読める） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf` |
| llama.cpp（ブランチ `engram-glimmer`。`build/` に CUDA 版、`build-cpu/` に CPU 版の `llama-tokenize`） | `~/develop/llama.cpp` |
| 学習済みアダプタ（Git 管理外） | `out/adapter_D.pt`, `out/adapter_D.gguf` |

## セットアップとテスト

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

モデルファイルが無い環境では、それを必要とするテストはスキップされる。

## ライセンス

MIT（[LICENSE](LICENSE)）。

- `patches/llama.cpp/` は llama.cpp（MIT）への変更。
- DeepSeek と Muse Glimmer の重み、学習済みアダプタ、ベンチマークの問題と回答はこのリポジトリに含まれない。
