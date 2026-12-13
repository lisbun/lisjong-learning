# 可視受入の診断（Issue #12 段階C）

[Issue #12](https://github.com/lisbun/lisjong-learning/issues/12) 段階Cの診断です。最小向聴の候補どうしの違いのうち、判断時点の可視受入で説明できる部分を、保存済みTRAIN 8対局・3,536行について測ります。実装は [diagnose_ukeire.py](../scripts/diagnose_ukeire.py)。計画は [v0](https://github.com/lisbun/lisjong-learning/issues/12#issuecomment-7665073324) と[レビュー](https://github.com/lisbun/lisjong-learning/issues/12#issuecomment-7665088904)に従います。

- 実データの実行範囲・コマンド・承認は、Issue #12 の実行票を正本とします。
- 段階B（向聴差の特徴）は保留のままです。学習・対局・後続の比較はこのコードに含まれません。

## データと情報境界

- **再構築するのはTRAIN 8対局だけです。** `run.json` の分割に従い、`source/raw/<id>.jsonl.gz` を読みます。各原本は、`run/manifest.json` の `content_sha256` と照合します。
- VALIDATION 2対局は、原本・metadata・`validation.rows` のどれも開きません。TRAIN以外のIDを再構築しようとすると停止します。
- 再構築の経路は、#1で行を作ったものと同じです。原本の検査に `initial10.events_for`、再構築に Arena `materialize_game`（`265ce05`）、照合に `adapters.games._collect` を使います。
- observerで受け取った `DecisionContext` は、教師行と観測順（ordinal）で対応付けます。手番の席と `training_row` の一致も確かめます。対局全体の成功と行のbyte一致を確認した後でだけ集計に使い、ファイルには保存しません。
- 実v1 workerにはラベルを除いた `D1` 要求だけを送ります。得た選択で段階Aの全集計（全体・対局別）を再計算し、段階Aの `result.json` と完全一致することを確かめます。

## 定義

- 最小向聴の候補 M は、段階Aと同じ Δs = 0 の打牌です。保存行から求めた s(a) と、`evaluate_post_discard_hands(d.input, …)` の値が全候補で一致することも確かめます。
- 可視受入 U(a) は `ukeire_count(打牌後の手牌, known_tile_counts(d.input), s(a))` です。
  - 打牌前の可視牌を数えます。自分の手牌、全員の副露、鳴かれていない河、ドラ表示牌です。鳴かれた牌は副露側で1回だけ数えます。
  - 山の実枚数・他家の手牌・未来の情報は使いません。
  - 同じ基礎牌種の候補（赤と通常、手出しとツモ切り）は同じ値になります。そうでなければ停止します。
- 最大受入 U\* は M での最大値です。
- **現物**は、他家のリーチ者全員の河にある牌種（`derive_riichi_safe_tiles` の `river_tile_types` の共通部分）だけを指します。
  - リーチ後に通った牌は含めません。リーチ後の見逃しフリテンと待ち不変の前提が、RiichiLabで未確認だからです。
  - リーチ者以外に対する安全は意味しません。

## 指標と分母

| 記号 | 分母 | 内容 |
| --- | --- | --- |
| N | 全行 | 全体の行数 |
| D1 | M に基礎牌種が2種以上ある行 | 受入で区別できる行、最大受入が1種に定まる行、最大受入の種数分布 |
| D2 | 教師・v1とも最小向聴の行 | 教師・v1の最大受入件数、2×2表、最大受入からの差（0 / 1–2 / 3–4 / 5–8 / 9以上） |
| D3 | D2のうち基礎牌種が違う行 | 教師の受入が多い / v1が多い / 同じ件数、差の合計 |
| R | 他家にリーチ者がいる行 | 現物が合法な行、教師・v1の現物選択、衝突（現物が合法だが最大受入候補に現物がない行）と、衝突時の教師・v1の選択 |

- 教師のみ最小・v1のみ最小・双方非最小の行は D2・D3 から除き、件数だけ記録します。
- 分母が0の率は null です。最小向聴0〜1と2以上の層別は探索的指標で、判定には使いません。
- 全体と、TRAIN内の分割順indexの対局別に出します。

## 判定（事前固定・推奨のみ）

判定は整数で厳密に比べます。分母が0の条件は不成立です。

| 条件 | 内容 |
| --- | --- |
| C1 余地 | D3で受入が異なる行が N の8%以上（N = 3,536 なら283行以上） |
| C2 方向 | D2で教師とv1の最大受入件数の差が D2 の5%以上、かつD3で受入が異なる行のうち教師の受入が多い行が60%以上 |
| C3 一貫性 | 対局ごとのD2で、教師の最大受入件数がv1より多い対局が6以上（同数は数えない） |

- すべて満たせば `propose_ukeire_comparison` です。C1だけ満たせば `hold_stage_c_no_teacher_alignment`、C1を満たさなければ `hold_stage_c_little_room` です。
- 後続の比較（v1 対 v1+受入差）は、特徴の定義・尺度・学習と推論の一致・守備の副作用を別の計画で固定し、承認を得てから行います。
- R は判定に使いません。ただし次の両方を満たす場合は、注意 `riichi_genbutsu_caution` を記録します。
  - R が N の5%以上
  - 衝突行で教師が現物を選んだ割合が50%以上
- 衝突が0件なら、注意は null（対象外）とします。

## 固定条件と停止

実データは固定 `CONFIG` だけを受け付けます。固定 `CONFIG` の内容は次のとおりです。

- 段階Aの `Config`
- 段階Aの `result.json` のSHA-256
- Arena `265ce05`（clean）、RiichiEnv 0.4.12
- native の `SOURCE_REVISION` `c0bf758` と拡張本体（`_lisjong_native._lisjong_native`）のSHA-256
- `riichi_safe_tiles.py` のSHA-256
- 上限・判定規則

**上限**: wall 900秒、ホストpeak RSS 2 GiB（対局・行ごとに検査）、workerの1応答5秒、出力1 MiB、開始時の空き容量1 GiB。

**停止条件**:

- identity・digestの不一致、未commitの変更
- 原本の欠落・hash不一致、TRAIN以外の対局
- replayの失敗・未解決 > 0・observationの不一致
- 行・対局件数の不一致、contextの入れ替わり・欠落
- 段階Aが再現しない、`known_tile_counts` の不整合
- workerの異常、上限超過

事前検査で止まった場合は何も作りません。開始後に止まった場合は、`result.json` に `stopped`（SIGINTは `interrupted`）と理由を残します。停止後は再実行・条件変更で補いません。

## 試験

Python 3.14、Arena `265ce05` の環境、`cargo build --locked` の後に、リポジトリ直下で実行します。

```sh
PYTHONPATH=/path/to/lisjong-arena/tests python -B -m unittest -v scripts.test_diagnose_ukeire
```

試験は実データを使いません。次を確認します。

- 手作りの判断での受入の既知値、鳴かれた牌の扱い、現物・衝突、リーチ後に通った牌を除くこと
- 集計の分母と、判定の整数境界
- context の対応付けと、入れ替わり・欠落での停止
- Arena の手作りfixtureログ10件を、#1と同じ経路で run にした後の段階A → 段階C の通し実行（VALIDATIONの原本と行を削除した状態で完走し、materializerに渡るのはTRAINだけ）
- 再構築の不一致・identity不一致で止まること
