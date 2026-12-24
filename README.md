# engram-glimmer

[English](#english) | [日本語](#日本語)

---

## English

**engram-glimmer grafts the Engram of DeepSeek-V4.1-Flash onto Muse Glimmer 1.5 30B, and reads the table from SSD instead of keeping it in RAM.**

The Engram is an n-gram hash table of 196.6 billion values (110.6 GB as IQ4_NL).
DeepSeek looks up 48 rows of it for every token and mixes them into its hidden state.
This project lets a different model, with a different tokenizer and a different hidden size, use the same table at inference time in llama.cpp.

It works end to end, and the measured effect is small:

- **Token level:** the loss on unseen Wikipedia text drops by about 1%: 2.023 → 2.004 nats per token on the original Meta weights, 2.096 → 2.074 on an abliterated variant. Rows from a shuffled table give no gain, so the gain comes from the table's content.
- **Question answering:** no detectable effect on a 128-question benchmark (56.25% → 53.91% on the original weights, 46.09% → 45.31% on the abliterated variant, both inside the run-to-run noise).
- **Cost:** generation slows from 8.2 to 7.9 tokens/s. The table stays out of RAM and out of the page cache.

### How it works

```
Muse Glimmer tokens ──► token bridge ──► DeepSeek n-grams ──► hash ──► 48 row ids
                                                                           │
                                               SSD (O_DIRECT, 144 B/row) ◄─┘
                                                                           │
final hidden state x ──────────────► x' = x + alpha · gate(x, e) · v(e) ◄──┘ rows e
                                          │
                                          ▼
                                       LM head
```

| Part | What it does |
|---|---|
| Token bridge | Re-tokenizes the tail of the text with DeepSeek's tokenizer, so the n-grams are the ones DeepSeek would have seen. The window starts at 32 bytes and doubles up to 1,024. |
| Hash | DeepSeek's own n-gram hash: 2-, 3- and 4-grams × 8 heads × 2 tables (layers 1 and 14) = 48 rows per position. |
| Row reader | Reads only those rows from the GGUF with `O_DIRECT` and a thread pool. A bounded row cache (64 MiB by default) holds hot rows. |
| Adapter | Projects the rows with DeepSeek's own value projection, maps them into Muse Glimmer's space, gates them by the hidden state, and adds the result just before the LM head. 74.7 M trained parameters, 263 MiB as F16. |

The adapter is trained without running the backbone: Muse Glimmer's final hidden states are dumped once, and each training run takes about 15 minutes.

### Quick start

The trained adapter is not distributed, so the quick start includes training it.

**You need**

| | |
|---|---|
| Machine | Linux, an NVMe SSD, a CUDA GPU that holds the 30B model (about 33 GB at Q8_0). Developed on a DGX Spark. |
| For training | About 66 GB of RAM and 96 GB of disk for `data/`. |
| Muse Glimmer | A GGUF of Muse Glimmer 1.5 30B (`$R` below). |
| Engram table | The GGUF file that holds `per_layer_token_embd.weight` of DeepSeek-V4.1-Flash-1214 (`$TABLE`). |
| DeepSeek metadata | Shard 1 of a split DeepSeek-V4.1-Flash-1214 GGUF (metadata only) and the official `tokenizer.json`. |

**1. Install**

```bash
git clone https://github.com/momonja/engram-glimmer && cd engram-glimmer
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" torch
.venv/bin/python -m pytest          # tests that need model files are skipped without them
```

**2. Build the patched llama.cpp**

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && cd ../llama.cpp
git checkout -b engram-glimmer 2cd6e67b0bc936324b0bc118ce43cfc77c344e70
git am ../engram-glimmer/patches/llama.cpp/*.patch
cmake -B build -DGGML_CUDA=ON
cmake --build build -j --target llama-server llama-cli llama-tokenize llama-engram-dump
cd ../engram-glimmer
```

**3. Prepare the DeepSeek side** (about 3 GB, by HTTP range requests, not the 510 GB checkpoint)

```bash
R=/path/to/Muse-Glimmer-1.5-30B-Q8_0.gguf
TABLE=/path/to/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf
D=/path/to/DeepSeek-V4.1-Flash-1214        # holds tokenizer.json
L=../llama.cpp

.venv/bin/python tools/make_vocab_only_gguf.py /path/to/DeepSeek-shard-00001-of-0000N.gguf $D/vocab.gguf
.venv/bin/python tools/fetch_donor_weights.py $D/partial
```

**4. Build the training data and train the adapter**

```bash
mkdir -p data/hidden out
.venv/bin/python tools/fetch_corpus.py data/corpus --docs-dir $L/docs
.venv/bin/python tools/tokenize_corpus.py --recipient $R --llama-tokenize $L/build/bin/llama-tokenize \
    --out-dir data/tokens data/corpus/*.txt
for n in wiki_ja wiki_en code eval_wiki_ja eval_wiki_en eval_books_ja eval_docs_en; do
  $L/build/bin/llama-engram-dump -m $R --tokens data/tokens/$n.i32 --out-final data/hidden/$n.final.f16
done
.venv/bin/python tools/build_engram_features.py --recipient $R --donor-gguf $D/vocab.gguf \
    --donor-tokenizer $D/tokenizer.json --table $TABLE --out-dir data/engram data/tokens/*.i32
.venv/bin/python tools/train_adapter.py --recipient $R --donor-gguf $D/vocab.gguf \
    --donor-dir $D/partial --layers 1 14 --center --lr-gate 3e-5 --out out/adapter.pt
.venv/bin/python tools/export_adapter_gguf.py --gguf-py $L/gguf-py out/adapter.pt out/adapter.gguf
```

**5. Run**

```bash
export LLAMA_ENGRAM_TABLE=$TABLE
export LLAMA_ENGRAM_DONOR=$D/vocab.gguf
$L/build/bin/llama-server -m $R --shard out/adapter.gguf -ngl 999
```

- Without the two variables and without `--shard`, the build behaves like upstream llama.cpp.
- `LLAMA_ENGRAM_SCALE=0` keeps the lookups but adds nothing: the output is byte-identical to the unmodified model.
- All settings and the checks against the Python reference are in [docs/phase3.md](docs/phase3.md).

### Results so far

Two recipients were tested, both as Q8_0 GGUF:

- **Original:** Muse Glimmer 1.5 30B with Meta's weights (the GGUF published by unsloth).
- **Abliterated variant:** CHiPS-Abliterated, on which the project was developed. It differs from the original in 13 of 731 tensors.

**Token-level loss** (172,166 held-out positions, difference from the unmodified model in nats per token, negative is better)

| Recipient | Unmodified loss | Graft, the right rows | Graft, rows of another position |
|---|---:|---:|---:|
| Original | 2.0232 | **−0.0191 ± 0.0009** | +0.0146 |
| Abliterated variant | 2.0964 | **−0.0223 ± 0.0009** | +0.0158 |

The adapter trained on the abliterated variant gives the same gain on the original without retraining. Controls, on the abliterated variant:

| Adapter | Rows at evaluation | Difference |
|---|---|---:|
| Trained on the real table | the right rows | **−0.0223 ± 0.0009** |
| Trained on the real table | rows of another position | +0.0158 |
| Trained on a shuffled table | the right rows | −0.0018 |
| No training (least-squares map only) | the right rows | −0.0018 |

**Runtime** (DGX Spark, Q8_0, all layers on GPU)

| | Unmodified | With the graft |
|---|---:|---:|
| Generation | 8.2 tokens/s | 7.9 tokens/s |
| Extra time per token | - | +3.1 ms |
| Resident memory of the process | 1.99 GB | 2.18 GB |

**Question-answering benchmark** (32 questions each from four datasets, thinking budget 2,048 tokens, temperature 0)

Original weights:

| | Unmodified | Graft |
|---|---:|---:|
| HLE-Gold | 11/32 | 13/32 |
| GPQA-Diamond | 26/32 | 22/32 |
| MMLU-ProX-JA | 27/32 | 27/32 |
| AA-Omniscience | 8/32 | 7/32 |
| **Overall** | **56.25%** | **53.91%** |

Abliterated variant, with controls:

| | Unmodified | Graft | Prefill only | Shuffled rows | Unmodified, 2nd run |
|---|---:|---:|---:|---:|---:|
| HLE-Gold | 5/32 | 5/32 | 5/32 | 6/32 | 9/32 |
| GPQA-Diamond | 23/32 | 23/32 | 23/32 | 23/32 | 21/32 |
| MMLU-ProX-JA | 25/32 | 24/32 | 26/32 | 25/32 | 25/32 |
| AA-Omniscience | 6/32 | 6/32 | 7/32 | 7/32 | 6/32 |
| **Overall** | **46.09%** | **45.31%** | 47.66% | 47.66% | 47.66% |

- Graft against unmodified: 7 questions gained and 10 lost on the original weights (McNemar p = 0.63), 5 gained and 6 lost on the abliterated variant (p = 1.00). Graft against shuffled rows: p = 0.58.
- A looser thinking budget does not bring the graft out. On the original weights, unmodified against graft is 72 / 69 with 2,048 thinking tokens, 79 / 77 with 8,192, 84 / 82 with 16,384 and 84 / 82 with 32,768 (p = 0.63, 0.75, 0.73, 0.73). The budget itself helps both configurations up to 16,384 (2,048 → 16,384: p = 0.012 and 0.011) and then levels off.
- Two runs of the same unmodified configuration (abliterated variant) disagree on 10 of the 128 questions, so every graft-against-unmodified difference above is inside the noise.
- The recipient matters more than the graft: the original weights answer 72 of 128 correctly, the abliterated variant 59 (16 questions gained, 3 lost, p = 0.004).
- The benchmark has the same shape as the one published for NemoSand, which reports 46.88% → 55.47% for a different graft on a different model. That result is not reproduced here.
- Details, grading and the differences from that benchmark: [docs/benchmark.md](docs/benchmark.md).

### Limitations

- The rows enter at one place, just before the LM head. Injection into middle layers is not implemented; training it needs backpropagation through the backbone.
- The token-level gain is about 1%, and top-1 accuracy is essentially unchanged (55.14% → 55.16% on held-out Japanese Wikipedia). This is the probable reason the benchmark does not move.
- Settings are environment variables, not command-line options.
- Long-running `llama-server` use has not been measured.

### Repository

| Path | Contents |
|---|---|
| `src/engram_glimmer/` | Python reference: GGUF reader, n-gram hash, token bridge, SSD row reader, adapter |
| `tools/` | Data preparation, adapter training and evaluation, GGUF export, runtime checks |
| `tools/bench/` | The question-answering benchmark: sampling, running, grading, review, report |
| `patches/llama.cpp/` | Patches against llama.cpp `2cd6e67` |
| `docs/` | Notes for each phase (in Japanese): [0](docs/phase0.md), [1](docs/phase1.md), [2](docs/phase2.md), [3](docs/phase3.md), [benchmark](docs/benchmark.md) |

### Credits and license

- The Engram layout and hash follow DeepSeek's published reference implementation (`inference/engram.py`, `inference/model.py`, MIT). This is an independent implementation.
- NemoSand is prior work on grafting the same Engram onto another model. None of its code, patches, adapters or data is used here.
- MIT ([LICENSE](LICENSE)). The patches modify llama.cpp (MIT). No model weights, no trained adapter and no benchmark questions or answers are in this repository.

---

## 日本語

**engram-glimmer は、DeepSeek-V4.1-Flash の Engram を Muse Glimmer 1.5 30B に移植し、表を RAM に載せずに SSD から読みながら推論する試みです。**

Engram は 1,966 億個の値を持つ n-gram ハッシュ表です（IQ4_NL で 110.6 GB）。
DeepSeek は 1 トークンごとにこの表から 48 行を引き、隠れ状態に混ぜます。
このプロジェクトは、トークナイザも隠れ次元も違う別のモデルが、同じ表を llama.cpp の推論中に使えるようにします。

一通り動きますが、測れた効果は小さいです。

- **トークン単位:** 未使用の Wikipedia 本文で、損失が約 1% 下がります。Meta 公式の重みそのままの元モデルで 2.023 → 2.004 nats/トークン、改変版（abliterated）で 2.096 → 2.074。行を入れ替えた表では改善しないので、表の中身に由来する効果です。
- **質問応答:** 128 問のベンチマークでは効果を検出できませんでした（元モデルで 56.25% → 53.91%、改変版で 46.09% → 45.31%。どちらも同じ構成を 2 回走らせたときのばらつきの内側）。
- **コスト:** 生成速度は 8.2 → 7.9 トークン/秒。表は RAM にもページキャッシュにも載りません。

### 仕組み

```
Muse Glimmer のトークン ──► トークンブリッジ ──► DeepSeek の n-gram ──► ハッシュ ──► 行 ID 48 個
                                                                                      │
                                                    SSD（O_DIRECT、144 バイト/行） ◄──┘
                                                                                      │
最終隠れ状態 x ──────────────────► x' = x + alpha · gate(x, e) · v(e) ◄───────────────┘ 行 e
                                        │
                                        ▼
                                     LM ヘッド
```

| 部品 | 役割 |
|---|---|
| トークンブリッジ | 文章の末尾を DeepSeek のトークナイザで切り直し、DeepSeek が見るはずの n-gram を作る。窓は 32 バイトから始めて 1,024 バイトまで倍にする。 |
| ハッシュ | DeepSeek と同じ n-gram ハッシュ。2・3・4-gram × 8 ヘッド × 表 2 つ（層 1 と層 14）で、1 位置あたり 48 行。 |
| 行リーダ | 必要な行だけを `O_DIRECT` とスレッドプールで GGUF から読む。上限つきの行キャッシュ（既定 64 MiB）によく使う行を置く。 |
| アダプタ | 行を DeepSeek 自身の値射影に通し、Muse Glimmer の空間に写し、隠れ状態でゲートをかけて LM ヘッドの直前に足す。学習するパラメータは 7,471 万個、F16 で 263 MiB。 |

アダプタの学習では本体を動かしません。Muse Glimmer の最終隠れ状態を一度書き出しておくので、学習 1 回は約 15 分です。

### クイックスタート

学習済みアダプタは配布していないので、手順にはアダプタの学習が含まれます。

**必要なもの**

| | |
|---|---|
| マシン | Linux、NVMe SSD、30B モデルが載る CUDA GPU（Q8_0 で約 33 GB）。開発は DGX Spark。 |
| 学習時 | RAM 約 66 GB、`data/` 用のディスク約 96 GB。 |
| Muse Glimmer | Muse Glimmer 1.5 30B の GGUF（以下 `$R`）。 |
| Engram 表 | DeepSeek-V4.1-Flash-1214 の `per_layer_token_embd.weight` を持つ GGUF ファイル（`$TABLE`）。 |
| DeepSeek のメタデータ | 分割された DeepSeek-V4.1-Flash-1214 GGUF の先頭シャード（メタデータだけ）と、公式の `tokenizer.json`。 |

**1. インストール**

```bash
git clone https://github.com/momonja/engram-glimmer && cd engram-glimmer
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" torch
.venv/bin/python -m pytest          # モデルファイルが要るテストは、無ければスキップされる
```

**2. パッチを当てた llama.cpp をビルド**

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && cd ../llama.cpp
git checkout -b engram-glimmer 2cd6e67b0bc936324b0bc118ce43cfc77c344e70
git am ../engram-glimmer/patches/llama.cpp/*.patch
cmake -B build -DGGML_CUDA=ON
cmake --build build -j --target llama-server llama-cli llama-tokenize llama-engram-dump
cd ../engram-glimmer
```

**3. DeepSeek 側の準備**（約 3 GB。510 GB のチェックポイント全体ではなく、必要な部分だけを HTTP の範囲指定で取得）

```bash
R=/path/to/Muse-Glimmer-1.5-30B-Q8_0.gguf
TABLE=/path/to/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf
D=/path/to/DeepSeek-V4.1-Flash-1214        # tokenizer.json を置いたディレクトリ
L=../llama.cpp

.venv/bin/python tools/make_vocab_only_gguf.py /path/to/DeepSeek-shard-00001-of-0000N.gguf $D/vocab.gguf
.venv/bin/python tools/fetch_donor_weights.py $D/partial
```

**4. 学習データを作り、アダプタを学習**

```bash
mkdir -p data/hidden out
.venv/bin/python tools/fetch_corpus.py data/corpus --docs-dir $L/docs
.venv/bin/python tools/tokenize_corpus.py --recipient $R --llama-tokenize $L/build/bin/llama-tokenize \
    --out-dir data/tokens data/corpus/*.txt
for n in wiki_ja wiki_en code eval_wiki_ja eval_wiki_en eval_books_ja eval_docs_en; do
  $L/build/bin/llama-engram-dump -m $R --tokens data/tokens/$n.i32 --out-final data/hidden/$n.final.f16
done
.venv/bin/python tools/build_engram_features.py --recipient $R --donor-gguf $D/vocab.gguf \
    --donor-tokenizer $D/tokenizer.json --table $TABLE --out-dir data/engram data/tokens/*.i32
.venv/bin/python tools/train_adapter.py --recipient $R --donor-gguf $D/vocab.gguf \
    --donor-dir $D/partial --layers 1 14 --center --lr-gate 3e-5 --out out/adapter.pt
.venv/bin/python tools/export_adapter_gguf.py --gguf-py $L/gguf-py out/adapter.pt out/adapter.gguf
```

**5. 実行**

```bash
export LLAMA_ENGRAM_TABLE=$TABLE
export LLAMA_ENGRAM_DONOR=$D/vocab.gguf
$L/build/bin/llama-server -m $R --shard out/adapter.gguf -ngl 999
```

- 2 つの環境変数を設定せず `--shard` も付けなければ、本家の llama.cpp と同じ動作です。
- `LLAMA_ENGRAM_SCALE=0` にすると、表は引くが何も足さない状態になり、出力は無改造モデルとバイト単位で一致します。
- 設定の一覧と、Python の参照実装との突き合わせは [docs/phase3.md](docs/phase3.md) にあります。

### 現状の結果

本体は 2 種類で試しました。どちらも Q8_0 の GGUF です。

- **元モデル:** Meta 公式の重みそのままの Muse Glimmer 1.5 30B（unsloth が公開している GGUF）。
- **改変版:** CHiPS-Abliterated。開発はこちらで進めました。元モデルとの違いは 731 テンソル中 13 個です。

**トークン単位の損失**（学習に使っていない 172,166 位置。無改造モデルとの差、nats/トークン、負が改善）

| 本体 | 無改造の損失 | 移植（正しい行） | 移植（別の位置の行） |
|---|---:|---:|---:|
| 元モデル | 2.0232 | **−0.0191 ± 0.0009** | +0.0146 |
| 改変版 | 2.0964 | **−0.0223 ± 0.0009** | +0.0158 |

改変版で学習したアダプタは、学習し直さなくても元モデルで同じように効きます。対照実験（改変版）:

| アダプタ | 評価時の行 | 差 |
|---|---|---:|
| 本物の表で学習 | 正しい行 | **−0.0223 ± 0.0009** |
| 本物の表で学習 | 別の位置の行 | +0.0158 |
| 行を入れ替えた表で学習 | 正しい行 | −0.0018 |
| 学習なし（最小二乗の写像だけ） | 正しい行 | −0.0018 |

**実行時**（DGX Spark、Q8_0、全層 GPU）

| | 無改造 | 移植あり |
|---|---:|---:|
| 生成速度 | 8.2 トークン/秒 | 7.9 トークン/秒 |
| 1 トークンあたりの追加時間 | - | +3.1 ms |
| プロセスの常駐メモリ | 1.99 GB | 2.18 GB |

**質問応答ベンチマーク**（4 データセットから各 32 問、思考上限 2,048 トークン、温度 0）

元モデル:

| | 無改造 | 移植 |
|---|---:|---:|
| HLE-Gold | 11/32 | 13/32 |
| GPQA-Diamond | 26/32 | 22/32 |
| MMLU-ProX-JA | 27/32 | 27/32 |
| AA-Omniscience | 8/32 | 7/32 |
| **総合** | **56.25%** | **53.91%** |

改変版（対照つき）:

| | 無改造 | 移植 | Prefill のみ | 行を入れ替えた表 | 無改造（2 回目） |
|---|---:|---:|---:|---:|---:|
| HLE-Gold | 5/32 | 5/32 | 5/32 | 6/32 | 9/32 |
| GPQA-Diamond | 23/32 | 23/32 | 23/32 | 23/32 | 21/32 |
| MMLU-ProX-JA | 25/32 | 24/32 | 26/32 | 25/32 | 25/32 |
| AA-Omniscience | 6/32 | 6/32 | 7/32 | 7/32 | 6/32 |
| **総合** | **46.09%** | **45.31%** | 47.66% | 47.66% | 47.66% |

- 移植と無改造の比較: 元モデルでは正解に変わった問題 7、誤答に変わった問題 10（McNemar p = 0.63）。改変版では 5 と 6（p = 1.00）。移植と「行を入れ替えた表」の比較は p = 0.58。
- 思考上限を緩めても移植の効果は現れません。元モデルでの正答数（無改造 / 移植）は、上限 2,048 トークンで 72 / 69、8,192 で 79 / 77、16,384 で 84 / 82、32,768 で 84 / 82 でした（p = 0.63、0.75、0.73、0.73）。上限を緩めること自体は 16,384 まではどちらの構成にも効き（2,048 → 16,384 で p = 0.012 と 0.011）、そこで頭打ちになります。
- 同じ無改造の構成（改変版）を 2 回走らせると、128 問中 10 問で正誤が入れ替わります。上の「移植と無改造」の差はすべてこのばらつきの内側です。
- 移植の有無より本体の違いのほうが大きく出ます。元モデルは 128 問中 72 問、改変版は 59 問に正解しました（正解に変わった問題 16、誤答に変わった問題 3、p = 0.004）。
- ベンチマークの形は NemoSand で公開されたものに合わせました。そちらは別のモデルへの別方式の移植で 46.88% → 55.47% と報告していますが、ここでは再現していません。
- 詳細、採点方法、元のベンチマークとの違いは [docs/benchmark.md](docs/benchmark.md) にあります。

### 制限

- 行を足すのは LM ヘッドの直前の 1 か所だけです。中間層への注入は未実装で、学習には本体の逆伝播が必要になります。
- トークン単位の改善は約 1% で、最尤トークンの正解率はほぼ変わりません（学習に使っていない日本語 Wikipedia で 55.14% → 55.16%）。ベンチマークが動かないのはおそらくこのためです。
- 設定は環境変数で、コマンドライン引数にはしていません。
- `llama-server` の長時間運用は未計測です。

### リポジトリの構成

| パス | 内容 |
|---|---|
| `src/engram_glimmer/` | Python の参照実装: GGUF の読み取り、n-gram ハッシュ、トークンブリッジ、SSD の行リーダ、アダプタ |
| `tools/` | データの準備、アダプタの学習と評価、GGUF への変換、実行系の検証 |
| `tools/bench/` | 質問応答ベンチマーク: 問題の抽出、実行、採点、判定の見直し、集計 |
| `patches/llama.cpp/` | llama.cpp `2cd6e67` に対するパッチ |
| `docs/` | 各段階の記録: [Phase 0](docs/phase0.md)、[1](docs/phase1.md)、[2](docs/phase2.md)、[3](docs/phase3.md)、[ベンチマーク](docs/benchmark.md) |

### 謝辞とライセンス

- Engram の構造とハッシュは、DeepSeek が公開している参照実装（`inference/engram.py`、`inference/model.py`、MIT）に従った独自実装です。
- 同じ Engram を別のモデルへ移植した先行研究として NemoSand があります。そのコード・パッチ・アダプタ・データは使っていません。
- MIT（[LICENSE](LICENSE)）。パッチは llama.cpp（MIT）への変更です。モデルの重み、学習済みアダプタ、ベンチマークの問題と回答はこのリポジトリに含まれません。
