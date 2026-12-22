# Phase 3 の結果（2026-12-22）

llama.cpp に統合し、Muse Glimmer の推論中に Engram の表を SSD から引いて、学習済みアダプタ経由で出力に反映できるようになった。
`llama-cli` での対話生成まで動作を確認した。

- 変更は `~/develop/llama.cpp` のローカルブランチ `engram-glimmer`（本家 `2cd6e67` の上に 2 コミット。2 つ目は実験用の切り替え）。
- 同じ内容のパッチを [patches/llama.cpp/](../patches/llama.cpp/) に置いた。

## 使い方

```bash
export LLAMA_ENGRAM_TABLE=~/models/DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file
export LLAMA_ENGRAM_DONOR=~/models/DeepSeek-V4.1-Flash-1214-GGUF/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf
~/develop/llama.cpp/build/bin/llama-server -m <Muse Glimmer の GGUF> --shard out/adapter.gguf -ngl 999
```

- 環境変数を設定せず `--shard` も付けなければ、動作は本家と同じ。
- アダプタの GGUF は `tools/export_adapter_gguf.py` で学習結果（`.pt`）から作る。

| 環境変数 | 意味 | 既定値 |
|---|---|---|
| `LLAMA_ENGRAM_TABLE` | Engram 表の GGUF。設定すると移植が有効になる | なし |
| `LLAMA_ENGRAM_DONOR` | DeepSeek の語彙とハッシュ定数を持つ GGUF（語彙だけのもので足りる） | なし |
| `LLAMA_ENGRAM_CACHE_MB` | 行キャッシュの上限 | 64 |
| `LLAMA_ENGRAM_THREADS` | 読み出しスレッド数 | 16 |
| `LLAMA_ENGRAM_SCALE` | アダプタの出力に掛ける倍率（0 で無効と同じ出力） | 1 |
| `LLAMA_ENGRAM_TRACE` | 引いた行 ID を追記するファイル（検証用） | なし |
| `LLAMA_ENGRAM_SCRAMBLE` | 0 以外の種を与えると、行 ID をバケット内の一対一写像で入れ替える（対照実験用） | なし |
| `LLAMA_ENGRAM_PREFILL_ONLY` | 1 にすると、1 トークンずつ処理する生成中は表を引かない（実験用） | なし |

## 実装

| 場所 | 内容 |
|---|---|
| `src/llama-engram-graft.{h,cpp}` | ブリッジ（DeepSeek のトークナイザで末尾の窓を切り直す）、n-gram ハッシュ、表の行リーダ |
| `src/models/muse-glimmer.cpp` | アダプタの重みの読み込みと、計算グラフへの注入 |
| `src/llama-kv-cache.{h,cpp}` | ある位置より前のトークンをさかのぼる関数。移植が有効なとき、セルにトークン ID を保持する |
| `src/llama-arch.{h,cpp}`、`src/llama-hparams.h` | アダプタのテンソル名、有効フラグ |
| `tools/engram-dump/` | 隠れ状態・ロジットの書き出し（アダプタの学習データ作成と検証用） |

設計上の要点：

- **表は RAM に載せない**。`O_DIRECT` で必要な行だけ読み、ページキャッシュも使わない。常駐するのは上限付きの行キャッシュだけ。
- **状態を持たない**。各位置の行 ID は、KV キャッシュに残っているトークンをさかのぼって、その都度求める。
  コンテキストの巻き戻し・再利用・複数シーケンスでも結果が変わらない。
- **出力する位置だけ引く**。注入点が LM ヘッドの直前なので、ロジットを出さない位置（プロンプトの途中）は表を読まない。
  プロンプト処理のコストは、長さによらず最後の 1 位置ぶん。
- **注入の計算**（表ごとに。`x` は出力ノルム後の隠れ状態、`rows` は 24 行 × 256 値）：

  ```
  v    = readout @ rms_norm(value @ rows) + readout_b
  gate = sigmoid(sum((gate_h @ rms_norm(x)) * (gate_e @ rms_norm(rows))) + gate_b)
  x   += gate * v
  ```

## 検証（`tools/check_runtime.sh`、評価用の日本語 Wikipedia 先頭 2,048 トークン）

| 確認したこと | 結果 |
|---|---|
| 行 ID が Python の参照実装と一致 | 2,048 位置すべて一致（うち 2,019 位置で表を引いた） |
| チャンクまとめ処理と 1 トークンずつの処理で行 ID が一致 | 完全一致 |
| `LLAMA_ENGRAM_SCALE=0` の出力が無改造モデルと一致 | バイト単位で一致 |
| ロジットが参照実装（PyTorch でアダプタを適用）と一致 | 最大差 0.050（アダプタによる変化は平均 1.30）。無改造モデル同士でも最大差 0.059 あり、同程度 |
| 表ファイルがページキャッシュに載っていない | 2,700 万ページ中 5 ページ（ヘッダのみ） |

- 1 トークンずつ処理した場合のロジットの最大差は 0.60 だが、無改造モデルでも 0.70 ある
  （参照側の隠れ状態がチャンクまとめ処理のものであるため。llama.cpp 自体の処理方法による数値差）。
- 上の表は中心化なしのアダプタ A での結果。出荷する中心化ありのアダプタ D（`readout.bias` を持つ）でも、
  英語 Wikipedia 先頭 1,024 トークンで同じ項目を確認した（行 ID は全位置一致、倍率 0 で無改造と一致、
  ロジットの最大差 0.049、無改造モデル同士で 0.052）。

## 速度とメモリ（DGX Spark、Muse Glimmer Q8_0、全層 GPU）

| 計測 | 無改造 | 移植あり |
|---|---:|---:|
| 逐次生成（`llama-cli`、96〜160 トークン） | 8.2 トークン/秒 | 7.9 トークン/秒 |
| 1 トークンずつ 2,048 トークン処理 | 252.6 秒 | 259.0 秒（+3.1 ms/トークン） |
| 全位置のロジットを出すまとめ処理（1,024 トークン/回） | 853 トークン/秒 | 558 トークン/秒 |
| プロンプト処理（`llama-cli`） | 278 トークン/秒 | 261 トークン/秒 |
| プロセスの最大常駐メモリ（1 トークンずつ） | 1.99 GB | 2.18 GB |

- 1 回の参照は 48 行（表 2 つ × 24 行）。読み出しに約 2.1 ms、ブリッジとハッシュに約 0.09 ms。
- 行キャッシュは 2,048 トークンで 23 MiB まで使い、読み出しの 10% がキャッシュで済んだ。
- アダプタの重みは GPU 側に約 263 MiB（F16）。
- 「全位置のロジットを出すまとめ処理」は perplexity 計測のような使い方で、通常の対話では起きない。

## 制限・未対応

- 注入点は LM ヘッドの直前だけ。中間層への注入は未実装（アダプタの学習にバックボーンの逆伝播が要る）。
- 設定は環境変数。コマンドライン引数にはしていない。
- 移植を有効にして保存したセッションファイルは、セルにトークン ID が加わるため無効時のものと互換でない。
- 不正な UTF-8 を含む文章の切り直しは Python 側と同じ規則（U+FFFD に置換）にしたが、突き合わせ検証はしていない。
- DFlash-2 の採択率への影響、`llama-server` での長時間運用は未計測（Phase 4）。
