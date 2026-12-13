# 門前手組みの適用条件 G-v1 と既存TRAINの診断（Issue #17）

[Issue #17](https://github.com/lisbun/lisjong-learning/issues/17) の最小設計と診断の実装。適用条件は [monzen_gate.py](../adapters/monzen_gate.py)、診断は [diagnose_monzen.py](../scripts/diagnose_monzen.py)。

- 実データの再構築・診断の実行範囲・承認は、Issue #17 の実行票を正本とする。このコードは実行の承認ではない。
- 結果は次の作業の推奨だけ。採用、Development指定、棋力の判定には使わない。

## G-v1：モデルが選ぶ判断

判断ごとに、行動を選ぶ前の `DecisionContext`（自席の手牌・ツモ、全員の公開された立直状態・副露・河の枚数、合法手）だけで判定する。教師、bot ID、対局ID、後の状態、非公開情報は読まない。教師行・推論・対照・集計で同じ関数を使う。

次の順に調べ、最初に当てはまった理由で親Policyへ委ねる。どれにも当たらなければG。

| 順 | 理由（記録名） | 内容 |
| ---: | --- | --- |
| 1 | `parent_forced` / `parent_riichi` / `parent_no_draw` / `parent_non_discard_available` | v1と同じ経路判定。強制手、自分の立直、ツモ牌なし（鳴き後）、打牌以外の合法手あり（立直・ツモ和了・槓・九種九牌） |
| 2 | `riichi_declared` | 誰かが立直を宣言済み（成立前を含む） |
| 3 | `meld_or_kan` | 誰かが副露・槓を持つ。自分の暗槓も含む。嶺上ツモは必ずここで除かれる |
| 4 | `late_turn` | 自分の打牌順（これまでの自分の打牌数+1）が10以上 |
| 5 | `pre_draw_tenpai` | ツモ前の13枚が構造聴牌 |
| 6 | `tenpai_discard_available` | 合法打牌のどれかで構造聴牌になる |

- 向聴は lisjong の `calculate_shanten`（門前なので通常形・七対子・国士の最小）。G内では向聴・受入で候補を絞らず、全合法打牌を採点対象にする。
- 親の第1打もツモ牌のある通常の手番（RiichiLab再構築・engineとも配牌後にツモが付く）。打牌順1。
- 9打目、全員の立直・副露なし、全候補非聴牌は暫定の実験境界で、安全性の保証や恒久的な方針ではない。
- 局内のラッチはしない。毎判断で判定し直す。Policyは判断をまたぐ状態を持たず、教師行・推論・対照の判定が一致する。聴牌できた後に崩して再びGに入る例（再介入）は診断で数える。件数が多ければラッチ案を別仮説にする。

**引渡し**：G外は固定親がすべて選ぶ。聴牌に取る手番、待ち選択、立直・ダマ、宣言牌、守備、鳴き、和了、槓を含む。立直宣言とその宣言牌は別判断で、宣言後の新しい判断は自分の立直のため親へ行く。`GatedPolicy(parent, inner)` は、G内だけ `inner` を呼ぶ。どちらの失敗・不正な選択も、もう一方で代替しない。`GatedPolicy(parent, parent)` は親と同じ選択をする（四人比較の対照）。

**固定親**：D18 と同じ Arena `POLICY_CATALOG["placement-aware-speed-call"]`（lisjong `c0bf758` の `PlacementAwareSpeedCallPolicy()`、設定なし）。対局・席ごとに新しく作る。

## 既存TRAINの診断

#1 の TRAIN 8対局を、#12 段階C・#15 と同じ経路（`compare_genbutsu.reconstruct`）で1回だけ再構築する。全席の全判断をメモリ上で保持し、`result.json` だけを書く。VALIDATION の行・原本・metadata は開かない。新規取得・fit・対局はしない。

### 段階0：identity と再現

- #1 の run（`run.json`・`manifest.json`・`train.rows`・`model.txt`）、旧v1 worker、段階A・C、Arena `265ce05`、RiichiEnv 0.4.12、native、lisjong パッケージ全体（`*.py` の tree digest）、#15 の `result.json` と `model.v2.txt` を固定値と照合する。
- 再構築行が `train.rows` とバイト一致し、新worker が保存済み v1 モデルに旧workerと同じ応答を返し、#15 の TRAIN in-sample 層別集計（v1・v2）が完全に再現すること。

### 段階1：集計（定義）

| 区分 | 内容 |
| --- | --- |
| 全判断 | 判断種別（`turn` / `post_call_discard` / `call_response`）別の件数。`turn` は上表の理由別件数 |
| 席局 | (対局, 場風, 局, 本場, 席)。`observed`（その席の判断が1回以上観測された席局）、`with_own_turn`（自分の `turn` が1回以上観測された席局。割合の分母）、`without_own_turn`（観測はあるが自分の `turn` がない席局）を分けて出す。判断が1回も観測されない席局は数えず、開始した全席局の数・率は出さない。Gありの席局数、1席局あたりのG数、再介入（初回の聴牌可能打牌より後のG）、Gを抜けた理由（Gの後で最初のG外 `turn` の理由。なければ `no_later_turn`） |
| 機会 | 門前の手番で初めて聴牌できる打牌が合法になった打牌順、初めて立直が合法になった打牌順、教師の立直宣言の有無。配牌向聴（最初の `turn` が門前・打牌順1のときのツモ前13枚の向聴。他は `unknown`） |
| G行 | 教師・親・v1・v2 の選択。各組の完全一致（赤・手出し/ツモ切りを含む）と牌種一致。v1・v2 の平均交差エントロピー、均等分布の基準 ln(合法数) |
| 向聴・受入 | 段階A・Cと同じ定義。各方策の最小向聴の選択数・向聴の損失和。最小向聴の候補間で可視受入が異なる行で、最大受入の選択数と受入差の和 |
| 表現制約 | `lisjong-learning features` が返す v1 の8特徴。教師と同じベクトルの候補数 k、より小さい行動IDが同じベクトルを持つ行（同点規則で教師を選べない）、平均 ln k（softmax での交差エントロピーの下限）、保存済み v1 の最高点の同点 |
| 層 | 対局別、配牌向聴別、打牌順別、教師（bot ID）別の行数 |

- G では誰も立直していないので、v2 の現物フラグは全候補で0（定数）。G行に立直者・現物があれば停止する。
- 親は確率を出さないので交差エントロピーを割り当てない。親の選択は教師の局面に対する再生で、親自身が到達した局面ではない。
- 固定 v1・v2 はこの TRAIN で学習済みで、数値は in-sample の参考値。

### 事前に固定した推奨規則

| 項目 | 条件 |
| --- | --- |
| 支持 | G行 ≥ 300、かつ G行 ≥ 20 の対局が8対局中6以上 |
| フラグ：低い乖離 | 教師と親の牌種一致が G行の90%以上 |
| フラグ：局所特徴の限界 | 教師を同点規則で選べない行が G行の10%以上 |
| フラグ：低い対象率 | Gありの席局が、自分の `turn` が観測された席局（`with_own_turn`）の30%未満。開始した全席局に対する率ではない |

- 支持を満たせば `design_same_g_bc_comparison_on_train`（同じGで局所版と意味特徴版のBCを比べる計画へ。実行は別承認）、満たさなければ `propose_data_plan_before_fit`（fit より先に取得計画か境界の見直し）。
- フラグは次の計画の材料で、推奨は変えない。どれも統計的検定ではない。
- 対象率・初回の機会は教師の局面の記述で、学習したPolicyが実際に聴牌・和了できるかではない。再介入や低い対象率のフラグが出た場合、データの追加だけでなくGの境界の見直しも次の候補にする（別仮説として事前登録し、今回の閾値・母集団は結果後に変えない）。

### 上限と停止

| 項目 | 値 |
| --- | --- |
| 全体 wall | 1,800秒 |
| ホスト peak RSS | 2 GiB |
| worker の1応答 / features | 5秒 / 60秒・出力16 MiB |
| `result.json` | 1 MiB |
| 開始時の空き容量 | 1 GiB |

- wall・RSS はチェック点での監視、`features` の出力量は受け取った後の検査。外側の `timeout`・cgroup が強制停止の境界で、SIGKILL 等では `result.json` が残らないことがある。
- 実行中の入力の変化：`run.json`・`manifest.json`・`train.rows`・`model.txt`・#15 の `result.json`・`model.v2.txt`・旧/新worker の8ファイルは開始前と終了時の digest を比べる。TRAIN の原本は読み込んだ時点で manifest の digest と照合する（終了時の再hashはしない）。lisjong の tree・native・`riichi_safe_tiles.py` は事前検査で照合する。

identity・digest・行・件数の不一致、未commitの変更、再構築の失敗・未解決、G判断と保存行の不一致、G行の立直情報、親の例外・不正な選択、worker の異常・期限超過・不正応答、上限超過、実行中の入力の変化で停止する。事前検査で止まれば何も作らない。開始後は `result.json` に `stopped` と理由を残す。停止後に再実行・条件変更で補わない。

## 試験

```sh
cargo build --locked
python -B -m unittest -v adapters.test_monzen_gate
PYTHONPATH=/path/to/lisjong-arena/tests python -B -m unittest -v scripts.test_diagnose_monzen
```

- `test_monzen_gate`：手作りの局面で、各理由と評価順、9打目と10打目の境界、ツモ前聴牌・ツモで聴牌、七対子・国士の聴牌、他家の宣言済み立直・副露・暗槓、自分の暗槓、立直・ツモ・九種九牌・暗槓が合法な手番、赤五とツモ切りが別候補のまま残ること、点数・ドラ・局に依存しないこと。`GatedPolicy` の振り分け、親を内側にした対照が親と一致、立直2段階がどちらも親へ行くこと、内側の失敗を親で代替しないこと。
- `test_diagnose_monzen`：`features` の出力と拒否条件、衝突・同点規則・集計・推奨規則の境界。Arena の手作り fixture 10対局で #1 の run → 段階A → 段階C → #15 → 本診断を通し、TRAIN だけを再構築して完走すること、件数の整合、identity 不一致・v2 モデルの差替え・判定や親の失敗で停止すること。
