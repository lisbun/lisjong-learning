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

## v2：S3の4腕（Issue #29）

[Issue #29](https://github.com/lisbun/lisjong-learning/issues/29) の計画v1・v1.1に従う別の公開interface。腕の表だけが違い、G-v1、X、段階、`D3` 要求、同点処理、workerの扱い、失敗時の停止は上と同じ実装を使う。v1の腕、公開名、版は変えない。

| arm | G内の選択 |
| --- | --- |
| M2 | S2（[#25](https://github.com/lisbun/lisjong-learning/issues/25)）の全TRAIN意味特徴モデル |
| M0 | #19 の全TRAIN意味特徴モデル。**上の表と Arena #637 の「C2」と同じ** |
| E | 上と同じ参照方策 |
| HS | lisjong `PlacementAwareSpeedCallPolicy()`（設定なし）。四人比較の[固定親](monzen-gate.md)のG内の打牌。同点処理は固定親のまま |

- 接点は [host_one_player_v2.py](../adapters/host_one_player_v2.py)（`lisjong-learning-one-player-host-v2`）、腕は [one_player_arms_v2.py](../adapters/one_player_arms_v2.py)。集計は同じ件数を `lisjong-learning-one-player-gate-summary-v2` として返す。
- M2とM0は同じ見出しのモデルなので、取り違えは見出しでは分からない。実行側がSHA-256で束縛する。
- HSはG内の打牌だけ。立直、待ち選択、鳴き、守備は呼ばれないので、Heuristic Stable全体の比較ではない。版は導入済みのlisjongで、実行側が束縛する。
- 指標、判定、標本数、seed、費用、停止条件は Issue #29 を正本とし、局と集計はArenaが持つ。

```sh
python -B -m unittest -v adapters.test_one_player_v2
```

同じモデルでのv1のC2腕との一致（要求bytes、スコア、選択）、HSと固定親単体の同じ判断での一致、G外の全腕とXの一致、決定性、腕と集計の取り違え・別形式のモデル・worker異常での停止を確認する。`LISJONG_LEARNING_OLD_WORKER` に #19 のworkerを指定すると、新旧workerの応答も比べる。#19・S2のモデルは読まない。

### 外側の監督（`scripts/s3_launch.py`）

[s3_launch.py](../scripts/s3_launch.py) は、Arenaの `lisjong_arena.learning_one_player_v2` の `run` と `verify` をsystemdの一時サービスとして1回ずつ起動し、外側から時間とメモリを監督する。時計の監視と停止は S2 の [s2_launch.py](../scripts/s2_launch.py) の関数を変更せずに使う。対局、判定、入力の照合はArenaが行う。

| 期限（起動前の1つの時刻からの絶対値、`CLOCK_MONOTONIC_RAW`） | 本実行 | 合成リハーサル |
| --- | ---: | ---: |
| 起動前の照合の終了 | 300秒 | 300秒 |
| 対局の終了 | 12,600秒 | 3,000秒（短縮だけできる） |
| 検証の終了 | 14,100秒 | 3,300秒 |
| 終了後の照合、コピー、公開の終了 | 14,340秒 | 3,540秒 |
| 停止の猶予と記録を含む全体 | 14,400秒 | 3,600秒 |

- 全process合計のメモリは2 GiB、swapは0、出力は合計256 MiBまで。期限超過、メモリ超過、時計の飛び、監視の途絶で、サービスの全processを止める。
- 起動役自身の作業（照合、hash計算、コピー、公開）も、別processにして同じ監視のもとで動かす。期限が来ればprocess groupごと止める。
- `check` は対局せずに、版・worker・wheel・空き容量・電源と、Arenaが実入力から作るplanのdigestを確かめる。`run` は承認済みのplan digestと一致したときだけ始まり、証跡のディレクトリがあれば二度は始まらない。同じ承認値をArenaの `run` にも渡し、Arenaは実際に対局するplanを作った後、対局の前に照合する。
- Arenaの `verify` は、検証した全fileのSHA-256を返す。対局後、検証後、コピーの前後のfileが、すべてその値と一致することを確かめる。

**コピーを結果として使う条件**：`--collect` のディレクトリがあり、**かつ** 証跡の `launch.json` が `PASS` であること。片方だけでは使わない。

- コピーは `<名前>.partial` に作り、照合が終わってから1回の名前変更で公開する。`PASS` は公開と時刻の確認の後、最後に書く。
- 公開の後に停止した場合は `<名前>.STOP` へ移す。対局の元の出力と証跡は、どの場合も消さない。

```sh
python -B -m unittest -v scripts.test_s3_launch scripts.test_s2_launch
```

`test_s3_launch` は、Arenaの代わりの小さなmoduleを実際のコマンドで起動し、期限超過時の全processの停止、止まったコピーの強制終了、コピーの失敗と破損、検証後のfileの変更、公開後の期限超過、メモリ超過、出力の拒否、検証の不一致、planの不一致、二重起動の拒否を確かめる（systemdのユーザーマネージャーが必要）。

## 未確認

- engineの一人麻雀で実際に現れる合法手の組（暗槓・九種九牌の出現、宣言牌の候補）と、lisjongの待ち判定とengineの和了判定の一致は、Arena #637 が試験する。
- #19 の実モデルとworkerでの動作・費用は、Arena #637 の承認済み実行で確認する。
