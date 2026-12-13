# 同一Gの局所特徴版C0と意味特徴版C2のBC比較（Issue #19）

[Issue #19](https://github.com/lisbun/lisjong-learning/issues/19) の実装と実行準備。正本は #17 の [BC比較計画v0](https://github.com/lisbun/lisjong-learning/issues/17#issuecomment-7668326540)、[v1差分](https://github.com/lisbun/lisjong-learning/issues/17#issuecomment-7668421890)、[focused review](https://github.com/lisbun/lisjong-learning/issues/17#issuecomment-7668444991)。相違時は v1 と focused review を優先する。

- 意味特徴は [semantic_features.py](../adapters/semantic_features.py)、学習・採点は Rust の [batch.rs](../src/batch.rs)、比較は [compare_semantic.py](../scripts/compare_semantic.py)。
- 実データの再構築・特徴抽出・学習・評価は、Issue #19 の実行票のレビューとユーザーの個別承認の後に、固定票どおり1回だけ行う。このコードは実行の承認ではない。
- 教師模倣の探索的な比較。結果は次の投資判断の推奨で、採用・Development指定・棋力の判定には使わない。C0/C2 は対局経路（`DiscardPolicy` / `WorkerPolicy`）に接続していない。

## 比較する2つのモデル

どちらも [G-v1](monzen-gate.md) の G 行だけを、同じ教師・同じ合法集合（行動ID昇順）・同じ最適化で学習する。違いは特徴だけ。

| | C0（局所） | C2（意味） |
| --- | --- | --- |
| 重み | 8（v1 の局所特徴、Rust が計算） | 19（局所8 ＋ 下の11列） |
| 学習行 / 要求 | `T1` / `D1`（v1 と同じ行） | `T3` / `D3` |
| モデル | `discard-batch-local-v1` | `discard-batch-semantic-v1` |
| fit | `fit-batch-local` | `fit-batch-semantic` |

### C2 の11列（尺度は固定、データから推定しない）

判断ごとに `DecisionContext` だけから計算する。教師ラベル・後の結果・非公開情報は読まない（ラベルを変えても要求のバイト列は同じ）。打牌前の `known_tile_counts` を判断ごとに1回求め、全候補で共用する。向聴・受入は lisjong `structural_efficiency` の公開API（通常形・七対子・国士）。赤／通常、手出し／ツモ切りは別の行動のまま、11列は基礎牌種で決まる。

| 列 | 定義 |
| --- | --- |
| `shanten_gap` | min(打牌後向聴 − 候補内の最小, 2) / 2 |
| `ukeire_gap` | 同じ打牌後向聴の候補群で (群の最大 − 自分) / 群の最大。可視受入は未見枚数の和（`ukeire_count`）。群の最大が0なら0 |
| `kinds_gap` | 同上。有効牌種のうち未見枚数 > 0 の種類数 |
| `yakuhai_value` | その牌種が刻子・槓子として成立したときの役牌翻数 / 2（三元1、場風1、自風1、連風2）。雀頭に翻は付かない |
| `yakuhai_pair_break` | 打牌前にちょうど2枚ある役牌を打つなら1（3・4枚は0） |
| `discard_dora` | min(ドラ表示牌から数えた重複数, 2) / 2 |
| `remaining_same` | 基礎牌種の未見枚数 / 4（`derive_remaining_tile_inventory`）。真の山の枚数ではない |
| `middle_rank` | 数牌の3〜7 |
| `isolated` | 打牌前に1枚だけで、同色±2以内に牌がない（字牌は1枚なら1） |
| `ukeire_gap_x_one_shanten` | `ukeire_gap` × [候補内の最小打牌後向聴 = 1] |
| `shanten_gap_x_ordinal` | `shanten_gap` × 自分の打牌順 / 9 |

Learning 側で複製した規則はドラ表示牌の循環と役牌の翻数だけで、固定 lisjong（`l2a_encoding` の私的関数）との一致を全表示牌・全風で試験する。C2 は一手先の効率・価値と局所形が中心で、多手先の形・手役構想・待ちの質は表さない。

### `D3` / `T3` 行

```
D3 <ツモ牌> <手牌ID…> <合法ID昇順> <ID>:<11列のCSV> …
T3 <教師の行動ID> D3 …
```

- 先頭4欄は `D1` と同じで、合法IDは昇順・正規表記に限る。各候補に1欄、IDの順に一致し、11値すべて有限で 0〜1。欠落・重複・余分・範囲外・未知の版は拒否する。
- 1行の上限は `D3` が 16,385 バイト（14候補で約900バイト）。v1/v2/C0 の 1,025 バイトは変えない。
- `T3` の列を落としたものが保存済みの `T1` 行とバイト一致する（`project_v1`）。

## 最適化（C0・C2 共通）

- 目的関数：行平均の負の対数尤度 ＋ (λ/2)‖w‖²、λ = 0.01、切片なし、初期値0。logsumexp は最大値を引いて計算。
- Newton 方向：平均NLLのHessian に λI を1回だけ加えた行列を Cholesky 分解で解く（逆行列は作らない）。
- 大域化：Armijo（c = 1e-4、ステップ半減、1反復最大30回）。
- 収束：最大絶対勾配 ≤ 1e-9、最大100反復。判定は降下方向を求める前、100回目の更新の後にも行う。
- STOP：非有限値、分解の失敗、降下方向でない、探索上限、反復上限、重みの絶対値が 1e6 超。停止は関門不成立（HOLD）と区別する。
- fit はモデルを新規作成（既存は上書きしない）してから、標準出力に `FIT1 iterations=.. backtracks=.. objective=.. max_gradient=..` を1行書く。`adapters.worker.fit_model(..., version=C0|C2, stats=...)` がこの行を厳密に読む。
- 採点は v1 と同じ `S1` 形式。同点は最小の行動IDを選ぶ。

## 比較の実行（`compare_semantic.py`）

### 段階0：identity と再現

- #17 の診断と同じ照合（#1 の run、旧v1 worker、段階A・C、#15 の `result.json`・`model.v2.txt`、Arena `265ce05`、RiichiEnv 0.4.12、native、lisjong の tree digest、G の版）を `diagnose_monzen._identity_of` で行う。
- #17 の `result.json`（SHA-256 `0501505974129505d2f2235b5cb360df5708513c1c100168d35fd356af0f45d2`）：schema・`completed`・config digest `abc92b64…`・G 1,325行・対局別 177/188/167/114/209/180/36/254・推奨 `design_same_g_bc_comparison_on_train`・VALIDATION 未開封。
- 再構築行が `train.rows` とバイト一致し、新worker が保存済み v1 に旧worker と同じ応答を返し、#15 の v2 層別集計が再現すること（`diagnose_monzen.reproduce`）。

### 段階1：G 行

`diagnose_monzen.scan_gate`（#17 と同じコード）で全判断に G-v1 を当て、件数と対局別件数が #17 と一致すること、各 G 行が保存行であり、保存行の順（正準順。fit・集計はすべてこの順）に並ぶことを確認する。各行の `T3` を作り、`project_v1` が保存行と一致すること。

### 段階2：18回の fit

- 8対局それぞれを留保し、残り7対局の G 行で C0・C2 を fit、留保対局の G 行を採点する（16回）。36行の fold も除かない。
- 全TRAIN の G 行で C0・C2 を fit し、`model.c0.txt`・`model.c2.txt` として出力先に残す（2回、Git外。後続の固定候補で、採用ではない）。
- どれかの fit が失敗すれば STOP（B0）。再試行・追加 fit・λ 変更はしない。LOGO の一時モデルは終了時に消える。

### 段階3：関門（事前固定）

| 関門 | 条件 |
| --- | --- |
| B0 | 18回の fit がすべて収束（不成立は STOP） |
| B1 | LOGO 留保の全行平均の行動CE：C2 < C0 − 1e-12 |
| B2 | 対局等加重の平均CE差（fold ごとの C2 − C0 の単純平均）< −1e-12。8 fold すべてに留保行があること |
| B3 | CE が改善した fold（C2 < C0 − 1e-12）が8中6以上 |
| B4 | LOGO 留保の基礎牌種一致数（argmax の行動を基礎牌種へ写す）：C2 ≥ C0 |

CE は行ごとの損失を `math.fsum` で合計した f64。B1〜B4 がすべて成立すれば `propose_one_player_and_data_plan`、どれかが不成立なら `hold_semantic_v1_no_logo_gain`。結果を見た後で閾値・特徴・λ を変えない。

### 補助集計（判定に使わない）

- fold 別：留保行数、fit 行数・行と モデルの digest、`FIT1` の値、CE、kind CE（教師の基礎牌種に属する行動の確率和の −log）、完全一致・牌種一致。
- 打牌順（1〜3・4〜6・7〜9）別、配牌向聴別、教師（bot ID）別の同じ値。均等分布の基準 ln(合法数)。
- 衝突：教師と同じ特徴ベクトルの候補数 k、同点規則で教師を選べない行、最高点の同点、平均 ln k。C0 は局所8、C2 は局所8＋11列。
- 速度と価値（教師・C0・C2 の同じ行、親は含めない）：最小向聴の候補 = `shanten_gap` 0、その中の最大受入 = `ukeire_gap` 0。
  - **対応集計（共通の分母）**：最小向聴の候補間で受入が異なり、かつ教師・C0・C2 の3者がすべて最小向聴を選んだ行（`common_rows`）で、各者の最大受入の選択数・率と `ukeire_gap` の和。分母が0なら率は未定義（`null`）。
  - **個別の分母**（参考）：受入が異なる行のうち、各者が自分で最小向聴を選んだ行での最小向聴・最大受入の選択数と `ukeire_gap` の和。分母が列ごとに違うので、この値どうしは対応比較ではない。
  - **価値**：最大受入の候補の少なくとも1つが役牌対子崩しか表示ドラ打ちになる行（`value_at_stake`）で、どちらでもない選択（価値を残す）の数。最速の打牌がすべて価値を失う、あるいは速度と価値が必ず競合するという意味ではない。赤ドラ・確定打点を含む総価値でもない。
- 全TRAIN の重み（C2 は列名付き）と fit の記録。

### 上限と停止

| 項目 | 値 |
| --- | --- |
| 全体 wall | 900秒（#17 は約178秒で、うち約170秒は今回ない親の再生。C2 の列は1判断約13ミリ秒） |
| ホスト peak RSS | 2 GiB |
| fit 1回 | 60秒・CPU 60秒・アドレス空間 1 GiB |
| worker の1応答 / features | 5秒 / 60秒・出力16 MiB |
| `result.json` / 出力先全体 | 1 MiB / 16 MiB |
| 開始時の空き容量 | 1 GiB |

identity・digest・件数の不一致、未commitの変更、再構築の失敗、G 行・`T3` 行と保存行の不一致、fit の失敗、worker の異常・期限超過・不正応答、上限超過、実行中の入力の変化で停止する。事前検査で止まれば何も作らない。開始後は `result.json` に `stopped` と理由を残す。停止後に再実行・条件変更で補わない。

## 試験

```sh
cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked
cargo build --locked
python -B -m unittest -v adapters.test_semantic_features adapters.test_process
PYTHONPATH=/path/to/lisjong-arena/tests python -B -m unittest -v scripts.test_compare_semantic
```

- `test_semantic_features`：値域、向聴差・受入差・未見で絞った種類差、役牌（1〜4枚、客風、自風・場風・連風を全親・全場で lisjong と照合）、ドラ循環（全34表示牌で lisjong と照合）と上限、未見枚数、中張・孤立、交互作用、赤とツモ切り、拒否条件、要求にラベルがないこと、`project_v1`。
- `batch::tests`（Rust）：`D3` の解析と拒否、C0 の特徴が v1 と一致、収束、行順・初期値を変えた fit、入れ子（11列が0なら意味特徴の重みが0で C0 と同じスコア）、反復上限・Armijo・Cholesky の失敗、モデルの符号化、同点規則、`fit-batch-*` の新規作成・件数・`FIT1`、採点の振り分けと行の上限。
- `test_process`：worker を通した C0/C2 の fit、入れ子、版の取り違えの拒否、`FIT1` の厳密な解析。
- `test_compare_semantic`：関門の境界（margin、空の fold、各関門単独の不成立）、kind CE、速度と価値（共通の分母と個別の分母、1者だけ向聴を悪化させる行の除外）・衝突の集計。Arena の手作り fixture で #1 → 段階A → 段階C → #15 → #17 → 本比較を通し、18回の fit で完走すること、identity 不一致・#17 結果の改変・fit の失敗・`T3` 行の不一致・保存行の順でない G 行で停止すること。

合成試験の許容は計画 v1 のとおり（目的値の相対 1e-12、最大絶対勾配 ≤ 1e-9）。候補スコアの絶対 1e-8 は、勾配 ≤ 1e-9 と λ = 0.01 からは保証されない（強凸性から重みの差は最大 (‖g_a‖₂ + ‖g_b‖₂)/λ、候補スコアの差はさらに候補特徴のノルム ‖x‖₂ を掛けた値以下）。合成データで 3.1e-8 の差を観測したため、試験は重みの差をこの上界で、候補スコアの差を「重みの上界 × 最大の候補特徴ノルム」と 1e-8 の大きい方で比べる。この許容は合成試験だけのもので、本実行の CE margin（1e-12）や同点規則には使わない。収束条件・本実行の手順は変えていない。
