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
| 2 | アダプタ（射影とゲート）の学習と評価 | 未着手 |
| 3 | llama.cpp への統合（C++ のブリッジと SSD リーダ） | 未着手 |
| 4 | 速度・メモリ・DFlash-2 採択率の計測、常駐サービス化 | 未着手 |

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
| `tools/` | 計測・取得・検証スクリプト |

## 使うファイル

| 役割 | パス |
|---|---|
| Engram 表（IQ4_NL、110.6 GB） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file` |
| DeepSeek のメタデータ（先頭シャード） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` |
| DeepSeek 公式の設定・トークナイザ・参照実装 | `~/models/DeepSeek-V4.1-Flash-1214/` |
| DeepSeek の部分取得した重み（約 3 GB） | `~/models/DeepSeek-V4.1-Flash-1214/partial/` |
| Muse Glimmer 本体（Q8_0） | `~/.lmstudio/models/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF/` |
| DeepSeek の語彙だけの GGUF（llama.cpp で読める） | `~/models/DeepSeek-V4.1-Flash-1214-GGUF/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf` |
| llama.cpp（本家。`build-cpu/bin/llama-tokenize` をビルド済み） | `~/develop/llama.cpp` |

## セットアップとテスト

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

モデルファイルが無い環境では、それを必要とするテストはスキップされる。
