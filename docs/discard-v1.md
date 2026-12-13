# 通常打牌モデル v1

[MVP #1](https://github.com/lisbun/lisjong-learning/issues/1) で実学習と開発比較に使った通常打牌の契約。[初回学習・半荘接続の実行記録と手順](initial-run.md)に、合成検査と実データでの検証範囲を記す。

## どの手をモデルで選ぶか

自席にツモ牌があり、リーチ宣言前で、すべての合法手が打牌かつ2候補以上のときだけ採点する。強制手、リーチ宣言後、ツモ牌なし、打牌以外も選べる場合は、この順で理由を記録して親Policyに委ねる。親の選択も `execute_policy` で検証する。学習時も同じ条件で教師行を作る。

[Python アダプター](../adapters/discard_policy.py) は自席の手牌、ツモ牌、合法打牌だけを列挙して Rust に渡す。ツモ牌は手牌に含まれる。合法手は Arena の復元または対局時の入力が正本。手牌から選択肢を足さない。赤五と通常の五、同じ牌の手出しとツモ切りはそれぞれ別候補とする。

[Rust](../src/discard.rs) は次の8特徴と重みの内積を計算する。順に字牌、数牌の一九、赤、ツモ切り、切った後の同種枚数、同色で差1の種類数、同色で差2の種類数、切る牌を含む順子の有無。形の計算では赤を通常の五にまとめる。手牌の局所的な形が中心で、場況・打点・押し引きは学習しない。

ゼロ初期化から入力順に1回ずつ、合法候補内のsoftmax交差エントロピーに対して学習率0.05で更新する。最大の**模倣スコア（logit）**を選ぶ。同点の場合は最小の行動IDを選ぶ。和了率・放銃率・期待値を表すスコアではない。

## 対局と教師の境界

[prepare_games](../adapters/games.py) の呼び出し元は、承認範囲内の完了対局について正規化したID、元データのSHA-256、教師席とbot IDの正確な対応を渡す。出所、終了日時、取得日時、利用条件・帰属・変換内容、ルール、版、同一seed・別表現の重複、終局までの完全性はホストで検証し記録する。ここでのID・ハッシュ検査だけではこれらを保証できない。

1. 入力全体でIDとハッシュの重複を拒否する。`discard-split-v1`、NUL、UTF-8対局IDの順に連結したバイト列のSHA-256昇順で先頭の事前指定数を開発用validation、残りをtrainにする。全席・全局・派生行は元対局と同じ側に置く。別バッチに分けて再分割しない。
2. ホストの `replay(game, observe)` は [Arena の materialize_game](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/src/lisjong_arena/riichilab_source_pilot/materialization.py) に検証済みのevents、`game_id`、`target_seats=dict(game.teachers)`、確定した `game_mode`、`decision_observer=observe` を渡して結果を返す。未解決行は推測で加えず、理由別件数をホストで記録する。強制手も通知される。強制手を除く各通知は、ホストの行と対局ID・順序・席・教師ID・判断種別・候補数・実打の符号まで照合する。対局の復元失敗、識別子や件数の不一致、空の分割はバッチをエラーにする。
3. 各行の対局・席・観測順を追跡できるようにする。学習に渡すのは `partition.train` の各 `row` だけ。検証側の正解は推論要求と別に比較する。モデルと入力一覧、分割、教師条件、コード版、設定、各ファイルのdigestを関連付けて保管する。

[初回実行版のArena](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/pyproject.toml) とRiichiEnv 0.4.12で、[新条件](https://github.com/lisbun/lisjong-project/issues/86)の固定10対局をすべて再構築できた（[初回学習](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663333518)）。新旧のログや既存の独立評価データは混ぜない。

## プロセス間の契約

すべて改行終端のASCII。入力は1行1024バイト以内。牌IDは萬・筒・索・字牌の順に0〜33（字牌は東南西北白發中）、赤五萬・筒・索は34〜36。行動IDは `2 * 牌ID + ツモ切りフラグ(0/1)`。席は同一判断内で共通なので省く。

| 方向 | 形式 |
| --- | --- |
| 推論要求 | `D1 ツモ牌ID 手牌IDのCSV 合法行動IDのCSV` |
| 学習専用 | `T1 正解行動ID`、空白、上記の推論要求 |
| モデル | `discard-linear-v1` と空白区切りの有限な重み8個 |
| 応答 | `S1 選択行動ID` と行動ID昇順の `行動ID:logit` の列 |

`lisjong-learning fit NEW_MODEL_PATH ROW_COUNT` は標準入力の学習行数・内容を確認後、指定先に新規作成する。既存ファイルは上書きしない。成功終了を確認したものだけを保管し、モデルを含む出力はGit作業領域外の保護された場所に置く。

`lisjong-learning score` には最初にモデル1行、以後は判断ごとに推論要求を送る。`DiscardPolicy(parent, model_bytes, expected_sha256, writer, reader)` に承認済みモデルのバイト列、別途固定したSHA-256、子プロセスのバイナリstdinとstdoutを渡す。digestの一致とRustの `READY1` を確認する。1本のストリームは直列で使用する。通信エラーやモデル・候補・選択の不一致があればその場で中止し、ストリームを再利用しない。ホストは [worker.py](../adapters/worker.py) の `WorkerPolicy(parent, model_bytes, expected_sha256, (worker_path,), timeout=秒)` で起動・応答期限・中止時のkillと回収を任せられる。digestと形式は起動前に検査し、親を含むどの例外でもprocessを止める。終了は `close()` またはwith文で行い、正常終了（status 0・余分な出力なし）を確認する。

[Arenaのselector](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/src/lisjong_arena/lisjong_engine/policy_selector.py) は通常の `choose_action` を呼ぶ。記録時はホスト側で下記のように包み、同じ判断の `selected_action`、`analysis.route`、`analysis.logits` を取得する。記録用にモデルを再実行しない。委譲時のスコア列は空。

```python
from lisjong.policy_contract import execute_policy_with_trace


class Observed:
    def __init__(self, policy, sink):
        self.policy, self.sink = policy, sink

    def choose_action(self, decision):
        return execute_policy_with_trace(self.policy, decision, self.sink)
```

`lisjong-learning features` は診断専用（[Issue #17](monzen-gate.md)）。`D1` 要求だけを読み、各要求に `F1` と行動ID昇順の `行動ID:8特徴のCSV` を1行返す。モデル・ラベルは受け取らず、`fit`・`score` の契約は変えない。

[Issue #15](https://github.com/lisbun/lisjong-learning/issues/15) の v2（`D2`/`T2`/`discard-linear-v2`/`fit-v2`）は、この v1 の契約を変えない別の版として追加した。定義と比較は [genbutsu-comparison.md](genbutsu-comparison.md) を参照する。v1 のモデルは v2 の要求を、v2 のモデルは v1 の要求を拒否する。

[Issue #19](https://github.com/lisbun/lisjong-learning/issues/19) の C0/C2（`discard-batch-local-v1` / `discard-batch-semantic-v1`、`fit-batch-local` / `fit-batch-semantic`、要求 `D1` / `D3`）も、この v1 の契約（`fit`・`D1`/`T1`・`discard-linear-v1`・行の上限）を変えない別の版。定義は [monzen-bc-comparison.md](monzen-bc-comparison.md)。

## 合成テスト

- `cargo test --locked` でRustの学習計算、専用形式の保存と読込、採点、拒否条件、Python側の合成例と同じバイト列による実プロセス応答を検査する。
- `python -B -m unittest -v adapters.test_discard adapters.test_process adapters.test_run` は既存Arena環境（Python 3.14、[lisjong の契約](https://github.com/lisbun/lisjong/tree/c0bf758d30696296839d67bad9ad4b95b4385651/src/lisjong/policy_contract) と同版の `lisjong.action_vocabulary` がimport可能）で、`cargo build --locked` の後に実行する。`test_discard` は合成の応答とreplay通知、`test_process` と `test_run` は実際のRust子プロセスを使う（[検証範囲](initial-run.md#1-構成と検証範囲)）。
