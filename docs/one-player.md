# 一人麻雀による門前手組みの最小評価：Learning側（Issue #22）

[Issue #22](https://github.com/lisbun/lisjong-learning/issues/22) の計画v1・ChatGPTのfocused review・ユーザー決定に従う、Learning側の実装の要約。方策は [one_player_policies.py](../adapters/one_player_policies.py)、実行hostとの接点は [host_one_player.py](../adapters/host_one_player.py)。

- 指標・判定規則・標本数・費用・停止条件・seed計画は、Issue #22 の計画v1とユーザー決定記録を正本とする。このコードは実行の承認ではない。
- 一人麻雀の局・山・合法手・採点・客観記録・集計・判定表の適用・Seed Registryは [Arena #637](https://github.com/lisbun/lisjong-arena/issues/637) が持つ。Learningはengine・Arenaをimportしない。
- 実モデルによる評価、学習、新規データ取得、seed操作はこの実装に含まれない。試験は手作りの判断と、合成行で当てた使い捨てモデルだけを使う。

## 3方策と共通出口方策X

各armは `GatedPolicy(X, inner)`。G-v1（[monzen-gate.md](monzen-gate.md)、変更なし）の内側では `inner` が、外側ではXが選ぶ。armの違いは `inner` だけ。

| arm | G内の選択 |
| --- | --- |
| C2 | #19 の全TRAIN意味特徴モデル（`discard-batch-semantic-v1`、`D3` 要求）。最大スコア、同点は最小行動ID |
| C0 | #19 の全TRAIN局所特徴モデル（`discard-batch-local-v1`、`D1` 要求）。同じ選択規則 |
| E | 参照方策：打牌後向聴最小 → 可視受入枚数最大 → 最小行動ID |

Xは次の順に選ぶ。

1. ツモ和了が合法なら和了（合法な立直より先）。
2. 立直成立後：唯一の合法打牌であるツモ切り。
3. 宣言牌（自分の立直宣言済み・未成立）：待ちの未見枚数の合計が最大 → 待ちの種類数が最大（未見0の種類も数える）→ 最小行動ID。聴牌を保てない候補があれば停止（`ValueError`）。
4. 立直が合法なら即立直（ダマなし）。
5. それ以外はEの規則で打牌。暗槓・九種九牌は選ばない。

向聴・待ち・可視受入は lisjong `structural_efficiency`（通常形・七対子・国士。判断ごとに打牌前の `known_tile_counts` を1回、#19と同じ）。待ちは `effective_tile_types` で、手牌に4枚ある種類を含まない（その単騎は聴牌と数えない）。未見枚数はPolicyから見える既知枚数の補数で、実際の残り山ではない。入力は自席の `DecisionContext` だけ。

一人麻雀の判断にない行動（見逃し・ロン・鳴き等）を含む合法手、打牌のない判断、1を超えるツモ和了、宣言牌での打牌以外の合法手、成立後のツモ切り・ツモ和了・暗槓以外の合法手、ツモ牌のない・副露のある立直前の手番は、fail closedする。段階ごとの合法手の契約は [host_one_player.py](../adapters/host_one_player.py) のdocstringを正本とする。

## 解析記録

各判断の `ArmAnalysis` は arm、G-v1の `GateAnalysis`（理由とG内のモデル解析）、段階、手番の聴牌打牌の有無を持つ。

| 段階 | 自分の立直状態 | `tenpai_discard` |
| --- | --- | --- |
| `turn` | なし | 合法打牌のどれかで聴牌するか（G-v1 `closed_turn`） |
| `declaration` | 宣言済み・未成立（宣言牌） | なし |
| `riichi` | 成立後 | なし |

`GateSummary(arm)` は1 arm・1開始局分を数える `DecisionTraceSink`。`document()`（`lisjong-learning-one-player-gate-summary-v1`）は段階別・理由別の件数、G内判断数、再介入数（聴牌打牌のある手番の後のG内判断、#17の定義）を返す。他armの解析、G外の段階のG判定、段階と聴牌事実の不整合は拒否する。この記録はLearningの解析で、客観的な対局記録ではない。

## 実行hostとの接点

`host_one_player`（`lisjong-learning-one-player-host-v1`）だけをimportする。host-v1（[host.py](../adapters/host.py)）は変更しない。使い方・合法手の契約・`document()` の不変条件はモジュールのdocstringを正本とする。

- C0/C2はモデルのbytesとSHA-256を受け取り、起動前に検査する：1024バイト以下（workerが読むモデル行の上限内）、SHA-256一致、armのモデル見出し（`MODEL_HEADERS`）、末尾改行1つの1行。その後workerへ送り、`READY1` を要求する。Eはworker・モデルを受け取らない。
- 開始局・armごとに新しいarmと `GateSummary` を作る。armはcontext managerとして使い、終了時にworkerの正常終了を要求する。エラーではworkerを止めて回収し、他の方策へ代替しない。
- workerのCPU時間とpeak RSSは `usage`（Eは `None`）。

## 試験

`cargo build --locked` の後、Pythonアダプターと同じ環境で実行する。

```sh
python -B -m unittest -v adapters.test_one_player
```

Xの各規則と同点処理、Eの全候補との照合、G境界（打牌順9/10）と段階、C0/C2の要求bytesと #19 の採点経路との一致、G外でworkerへ要求しないこと、モデル同一性の拒否、workerの異常・方策エラー時の停止と回収、`GateSummary` の件数・再介入・拒否、決定性、公開名と版を確認する。合成モデルは試験用の使い捨てで、#19 のモデルは読まない。

## 未確認

- engineの一人麻雀で実際に現れる合法手の組（暗槓・九種九牌の出現、宣言牌の候補）と、lisjongの待ち判定とengineの和了判定の一致は、Arena #637 が試験する。
- #19 の実モデルとworkerでの動作・費用は、Arena #637 の承認済み実行で確認する。
