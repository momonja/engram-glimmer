# Phase 2 の結果（2026-12-22）

Engram の行を Muse Glimmer の出力に反映するアダプタを学習し、未使用の文章で次トークン予測の損失を測った。

**結論**：Engram の中身は Muse Glimmer に転移する。ただし効果は小さい。

- 中心化したアダプタ（D）で、未使用の Wikipedia 記事の損失が 2.0964 → 2.0741 nats/トークン（−0.022、約 1.1%。perplexity 8.14 → 7.96）。
- 同じアダプタを、表の行を入れ替えた対照（G）で学習すると −0.002 にとどまる。改善は Engram の中身に由来する。
- アダプタをまったく学習しなくても、DeepSeek 自身の射影と語彙対応だけで −0.0018（標準誤差 0.0004）。別の位置の行を入れると逆に +0.0025 悪化する。
- 一方、Engram を使わない単純な補正のほうが損失は大きく下がる（後述の B：−0.055）。「損失を下げる手段」としては Engram の移植は割に合わない。

## 方式

注入点は Muse Glimmer の出力ノルムの直後（LM ヘッドの入力）。位置ごとに、表 1 つにつき 24 行 × 256 値を引く。

```
u     = rms_norm(W_value e)                 DeepSeek 自身の値射影（wkv の value 部分、5120 次元）
v     = Qn (u - u_mean)                     Muse Glimmer の LM ヘッド入力の空間へ（6656 次元）
gate  = sigmoid(s <P_h n(x), P_e n(e)> / sqrt(r) + b)
x'    = x + alpha * gate * v
```

- `Qn` の初期値は、両モデルに共通する 90,191 トークンの出力埋め込みから最小二乗で求めた写像（文章は使わない）。
- `alpha` は 0 から始める。学習前のアダプタは出力を変えない。
- `u_mean`（中心化）は学習用文章での `u` の平均。これを引くと、行の内容によらず同じベクトルを足すことができなくなる。
- 学習するのは `Qn`・ゲート・`alpha`（7,471 万パラメータ）。`W_value` は DeepSeek の値のまま固定。

**本体を動かさずに学習する**：注入点が最終層なので、Muse Glimmer の最終隠れ状態を一度書き出しておけば、
アダプタの学習は「隠れ状態 + Engram の行 → LM ヘッド → 損失」だけで済む。1 回の学習は約 15 分。

## データ

| 用途 | 内容 | トークン数 |
|---|---|---:|
| 学習 | Wikipedia 日本語 30 記事、英語 30 記事、llama.cpp のソースコード | 1,161,200 |
| 検証（dev） | 学習に使っていない Wikipedia 日本語 10 記事・英語 10 記事の前半 | 169,818 位置 |
| 評価（test） | 同じ記事の後半 | 172,166 位置 |
| 別分野の評価 | 日本語 Wikibooks（教科書・民法・料理）、英語の技術文書（llama.cpp の docs） | 122,556 / 66,278 |

- 1,024 トークンごとに独立した系列として処理した（先頭に BOS）。
- 途中経過の選択（最良時点の保存）は dev で行い、数値は test で報告する。

## 結果（test、無改造モデルの損失 2.0964 との差。負が改善）

| 記号 | アダプタ | 学習時の行 | 正しい行で評価 | 別の位置の行で評価 |
|---|---|---|---:|---:|
| — | 学習なし（`alpha` だけ dev で選ぶ） | — | −0.0018 ± 0.0004 | +0.0025 ± 0.0002 |
| A | 中心化なし | 正しい行 | −0.0611 | −0.0558 |
| B | 中心化なし | 別の位置の行 | −0.0550 | −0.0553 |
| **D** | **中心化あり** | **正しい行** | **−0.0223 ± 0.0009** | +0.0158 |
| E | 中心化あり | 別の位置の行 | −0.0163 ± 0.0004 | −0.0167 |
| G | 中心化あり | 入れ替えた表の行 | −0.0018 ± 0.0002 | +0.0005 |

± は標準誤差（1,024 トークンのチャンク単位で求めた。約 170 チャンク）。

読み方：

- **A と B**：中心化しないと −0.061 下がるが、行を別の位置のものに差し替えても −0.056 下がる。
  大半は「どの位置にも同じベクトルを足す」ことで得られる改善で、行の内容とは関係がない
  （出力の偏りを文章の種類に合わせて直しているだけ）。A の数字を Engram の効果と呼ぶことはできない。
- **D**：中心化するとこの経路が塞がる。それでも −0.022 下がり、行を別の位置のものにすると無改造より悪くなる（+0.016）。
  D は行の内容に頼っている。
- **G**：表の行を「同じ n-gram には常に同じ行、ただし別の n-gram の行」に入れ替えて、D と同じ設定で学習した。
  n-gram を見分ける手がかりは残るが、表が学習した内容は失われる。結果は −0.002。
  D の改善は「n-gram ごとの補正をアダプタが暗記した」のではなく、Engram の行の中身による。
- **E**：中心化しても、別の位置の行で学習すると −0.016 下がる。ゲートが隠れ状態 `x` に依存するため、
  行をただの雑音として使って「`x` に応じた一律の補正」を作れてしまう。これも Engram とは関係のない改善。
  D ではゲートがほぼ常に全開（平均 0.99）になり、この経路は使われていない。

### 文章の種類ごと（アダプタ D）

| 文章 | 無改造の損失 | 正しい行 | 同じ文章内の別位置の行 | 最尤トークンの正解率（無改造 → D） |
|---|---:|---:|---:|---:|
| Wikipedia 日本語（test） | 2.0954 | −0.0235 ± 0.0011 | −0.0036 | 55.14% → 55.16% |
| Wikipedia 英語（test） | 2.0981 | −0.0203 ± 0.0015 | +0.0056 | 53.75% → 53.83% |
| Wikibooks 日本語（別分野） | 1.7792 | −0.0147 ± 0.0008 | −0.0039 | 59.26% → 59.20% |
| 技術文書 英語（別分野） | 1.3235 | −0.0021 ± 0.0011 | +0.0084 | 70.34% → 70.36% |

- 学習に使った種類の文章（Wikipedia）で最も効き、別分野では小さくなる。英語の技術文書ではほぼゼロ。
- 最尤トークンの正解率はほとんど変わらない。変わるのは確率の配分で、最尤トークンが入れ替わる位置は約 3〜5%。

### 学習なしの転移（表ごと、test）

| 使う表 | `alpha` | 正しい行 | 別の位置の行 |
|---|---:|---:|---:|
| 層 14 の表 | 0.6 | −0.0014 ± 0.0003 | +0.0028 |
| 層 1 の表 | 0.2 | −0.0005 ± 0.0001 | +0.0003 |
| 両方 | 0.4 | −0.0018 ± 0.0004 | +0.0025 |

層 14 の表のほうが、そのまま出力に読める情報を多く持つ（Phase 0 の観察と一致）。

## 判断

- Phase 2 の中止条件は「無改造と対照群の両方を上回らない」だった。D は無改造（−0.022）と、
  同じ設計の対照 G（−0.002）・別位置の行（+0.016）を上回るので、**中止条件には当たらない**。
- ただし E（Engram を使わない同規模の補正）との差は −0.006 しかなく、B（一律の補正）には及ばない。
  効果量は「実用上ほぼ体感できない」水準。生成速度は約 3〜4% 落ちる（Phase 3）。
- 出荷するアダプタは D とした。A のほうが損失は下がるが、その大半は Engram と無関係な補正で、
  学習した文章の種類（Wikipedia）に寄せているだけなので採らない。

## 効果が小さい理由（推定）

- Engram が持つのは「直前の 2〜4 トークンに続きやすいもの」という局所的な統計。30B のモデルの最終層は、それをほぼ自前で持っている。
- 最終層に足すだけでは、モデルがその情報を文脈と組み合わせて使えない。DeepSeek 自身は層 1 と層 14 の入力に足している。
- 表は DeepSeek の内部表現に合わせて学習されたもので、Muse Glimmer 向けには線形写像 1 つで読み替えているだけ。

## 今後の候補（未着手）

1. **中間層への注入**：Muse Glimmer の途中の層に足し、以降の層に使わせる。アダプタの学習に本体の逆伝播が必要
   （最後の数層だけを通す方法なら 1 台で可能）。効果が伸びる見込みが最も高い。
2. 学習データを増やす・種類を広げる（現在は 116 万トークン、Wikipedia 中心）。
3. `W_value` も学習する。容量が増えるぶん、同じ対照（E・G）を取り直す必要がある。

## 再現手順

```bash
R=<Muse Glimmer の GGUF>; G=~/models/DeepSeek-V4.1-Flash-1214-GGUF; L=~/develop/llama.cpp
.venv/bin/python tools/fetch_corpus.py data/corpus --docs-dir $L/docs
.venv/bin/python tools/tokenize_corpus.py --recipient $R --llama-tokenize $L/build-cpu/bin/llama-tokenize \
    --out-dir data/tokens data/corpus/*.txt
for n in wiki_ja wiki_en code eval_wiki_ja eval_wiki_en eval_books_ja eval_docs_en; do
  $L/build/bin/llama-engram-dump -m $R --tokens data/tokens/$n.i32 --out-final data/hidden/$n.final.f16
done
.venv/bin/python tools/build_engram_features.py --recipient $R --donor-gguf $G/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf \
    --donor-tokenizer ~/models/DeepSeek-V4.1-Flash-1214/tokenizer.json \
    --table $G/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file --out-dir data/engram data/tokens/*.i32
.venv/bin/python tools/train_adapter.py --recipient $R --donor-gguf $G/vocab-only/DeepSeek-V4.1-Flash-1214-vocab.gguf \
    --donor-dir ~/models/DeepSeek-V4.1-Flash-1214/partial --layers 1 14 --center --lr-gate 3e-5 --out out/adapter_D.pt
.venv/bin/python tools/export_adapter_gguf.py out/adapter_D.pt out/adapter_D.gguf
```

- 対照：B と E は `--train-rows mismatched`、A と B は `--center` なし（`--lr-gate` も既定値）、
  G は `build_engram_features.py --scramble-from data/engram --out-dir data/engram_scrambled` で作った特徴を `--engram-dir engram_scrambled` で使う。
- 学習中は RAM を約 66 GB 使う（特徴と隠れ状態をすべて載せるため）。`data/` は約 96 GB。
- 学習ログと結果は `out/train_*.log`（Git 管理外）。
