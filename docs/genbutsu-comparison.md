# 対リーチ共通現物フラグの比較（Issue #15）

[Issue #15](https://github.com/lisbun/lisjong-learning/issues/15) で使う、通常打牌 v1（8特徴）と v2（v1 に対リーチ共通現物フラグを1つ加えた9特徴）の比較です。実装は [compare_genbutsu.py](../scripts/compare_genbutsu.py) で、計画は [v0](https://github.com/lisbun/lisjong-learning/issues/15#issuecomment-7665605406) と[レビュー](https://github.com/lisbun/lisjong-learning/issues/15#issuecomment-7665633004)に従います。

- 実データでの実行範囲・コマンド・承認は、Issue #15 の実行票を正本とします。このコードは実行の承認を意味しません。
- 結論は推奨だけです。採用、Development指定、棋力・放銃率の判定には使いません。

## v2 の特徴とプロトコル

**特徴の定義**: 候補の基礎牌種が、他家のリーチ者全員の河の共通部分に入るときだけ1、それ以外は0です。

- 計算は #12 段階Cの `ukeire_facts` と同じです。[`derive_riichi_safe_tiles`](https://github.com/lisbun/lisjong/blob/c0bf758d30696296839d67bad9ad4b95b4385651/src/lisjong/belief/riichi_safe_tiles.py) の `river_tile_types` の共通部分を使い、リーチ者がいなければ空集合です。
- リーチ者には、宣言済みで成立前の者も含めます。河には、鳴かれた牌と宣言牌も含めます。
- 宣言後に通った牌は含めません。RiichiLabで前提規則が未確認だからです。
- 赤と通常、手出しとツモ切りは別の行動IDのままで、フラグの値は同じです。
- 1 は「対象のリーチ者全員にロンされない」ことだけを意味します。0 は「不明」で、危険を意味しません。

**プロトコル**: v1 の契約は変えません（[discard-v1.md](discard-v1.md)）。

| 方向 | 形式 |
| --- | --- |
| 推論要求 | `D2` と v1 と同じ3欄、空白、共通現物の基礎牌種（0〜33）の昇順・重複なしの CSV。なければ `-` |
| 学習専用 | `T2 正解行動ID`、空白、上記の推論要求 |
| モデル | `discard-linear-v2` と空白区切りの有限な重み9個（9番目が共通現物） |
| 学習 | `lisjong-learning fit-v2 NEW_MODEL_PATH ROW_COUNT`（`fit` は v1 専用のまま） |
| 応答 | v1 と同じ `S1` |

- `score` はモデルの見出しで版を決めます。異なる版の要求・ラベル・行の混在は拒否します。
- 1〜8番目の特徴と学習の計算順序は v1 と同じです。共通現物がない行だけで学習すると、v1 と同じ8つの重みと `w9 = 0` になります。
- ホストでは、[discard_policy.py](../adapters/discard_policy.py) の `request_v2` / `training_row_v2` が同じ関数から要求と学習行を作ります。`fit_model(..., version=V2)` も使えます。
- `DiscardPolicy` / `WorkerPolicy`（対局で使う経路）は v1 専用のままです。v2 を対局へ接続するには、別の計画が必要です。

**行の分類**:

| 記号 | 内容 |
| --- | --- |
| Z0 | 他家にリーチ者がいない |
| Z1 | リーチ者はいるが、合法な現物がない |
| Z2 | 全候補が現物 |
| G | フラグが候補ごとに異なる |

- Z0〜Z2 ではフラグが全候補で同じなので、そのフラグ自体は選択を変えません。`w9` が学ぶのは G 行からだけです。
- ただし再学習で `w1..w8` が変わるため、Z0〜Z2 でも v1 との差が生じます。これを副作用として測ります。

## 実行の段階

`compare()` を1回だけ実行し、新しい出力先（Git作業領域の外）に書きます。

### 段階0: 事前検査と再現（TRAINだけ）

- 次の identity を確認します。
  - 保存済みの run（`run.json`・`manifest.json`・`train.rows`・`model.txt`）、旧v1 release worker、段階A・Cの結果、Arena `265ce05`、RiichiEnv 0.4.12、native、`riichi_safe_tiles.py`
  - 新worker の SHA-256（実行票で事前に固定し、引数で渡す）
- 旧workerは段階Aと同じ照合に使います。新workerを旧の記録に照らして通そうとはしません。
- TRAIN 8対局を段階Cと同じ経路で再構築し、保存行とのバイト一致を確かめます。
- 各 `T2` 行の共通現物の欄を除き、`T1`/`D1` に戻したもの（v1形式への射影）が、保存済みの `T1` 行とバイト一致することを確かめます。
- 新workerについて、次の4点を確かめます。
  - 保存済み v1 モデルへの応答が、TRAIN全行で旧workerと1行ずつ一致する
  - v1 の再学習が `model.txt` とバイト一致する
  - TRAIN の loss・accuracy が `run.json` と完全一致する
  - 段階Cの全体・対局別の結果が完全に再現する

### 段階1: TRAINでの学習とLOGO（VALIDATIONは使わない）

- 全TRAINで v2 を学習し、重み、Z0〜G の件数、in-sample の指標、現物と衝突の選択、要求生成の費用を記録します（記述のみ）。
- LOGO では、TRAIN の分割順 index k = 0..7 ごとに、k 以外の7対局の行を元の順序で使い、v1・v2 をゼロ初期化から学習して、対局 k で採点します。
- 各 fold について、入力とモデルの SHA-256、G 行の数、CE、一致件数を記録します。fold のモデルは出力先の中の一時ディレクトリに置き、終了時に削除します。
- fit は合計18回です（全TRAINで2回、LOGOで16回）。

| 関門 | 条件 |
| --- | --- |
| L1 | 全TRAINで学習した v2 の `w9 > 0` |
| L2 | 全 fold の G 行をまとめた平均CE（行数加重）が v2 < v1 |
| L3 | G 行のCEが改善した fold が6以上（G 行が0件の fold は改善なしと数える） |

- 1つでも満たさなければ `hold_not_learned_on_train` として正常終了します。このとき `validation.rows` と VALIDATION 2対局の原本は、読み込みも hash 計算もしません。事前検査で読む `run.json`・`manifest.json` には、#1 で記録済みの VALIDATION 対局の ID・行数・v1 指標も含まれますが、行・原本・再構築には触れません。
- LOGO の閾値は開発投資の関門で、統計的な検定ではありません。特徴は #12 で TRAIN から選んでいるので、LOGO も独立した評価ではありません。

### 段階2: 開発用VALIDATION（L1〜L3 をすべて満たした場合だけ）

- `validation.rows` の SHA-256 と、VALIDATION 2対局の境界を照合します。
- 2対局を再構築し、v1 の VALIDATION loss・accuracy が `run.json` と完全一致することを確かめます。
- v1、v2、`v1_w9`（v1 の8つの重みに v2 の `w9` を加えたもの）を採点します。`v1_w9` で、フラグの直接の効果と、重みの再学習による変化を分けます。

| 条件 | 内容 |
| --- | --- |
| V0 標本 | VALIDATION の G 行が30以上 |
| V1 対象局面 | G 行で CE(v2) < CE(v1)、かつ教師との一致件数が v2 ≥ v1 |
| V2 全体 | 全行で CE(v2) < CE(v1) |
| V3 副作用 | Z0 行で CE(v2) − CE(v1) ≤ 0.02（浮動小数点で比較）、かつ一致件数の減少 × 100 ≤ 2 × Z0 行数。Z0 が0行なら不成立 |

| 結果 | 推奨 |
| --- | --- |
| V0 を満たさない | `inconclusive_validation_support` |
| V0 は満たし、V1 を満たさない | `hold_no_validation_effect` |
| V1 は満たすが、V2 または V3 を満たさない | `hold_local_gain_with_side_effect` |
| すべて満たす | `propose_play_comparison_plan` |

- 30行は最低限の支持数で、検出力を保証しません。
- 記述として、次を出します。判定には使いません。
  - Z0/Z1/Z2/G 別と全体の CE・一致件数・v1 との行動変更数
  - 2対局それぞれの結果
  - G 行での教師×モデルの現物選択の表と、G 行で選択が変わった件数
  - 衝突行での現物／最大受入／その他の選択と、最小向聴の選択数

## 上限と停止

**上限**:

| 項目 | 値 |
| --- | --- |
| 全体の wall | 900秒 |
| ホストの peak RSS | 2 GiB |
| worker の1応答 | 5秒 |
| fit 1回 | wall 60秒、CPU 60秒、AS 1 GiB |
| `result.json` | 1 MiB |
| 出力ディレクトリ全体（LOGO の一時ファイルを含む） | 64 MiB |
| 開始時の空き容量 | 1 GiB |

外側の時間・メモリ上限は実行票で固定します。

**停止条件**:

- identity・digest の不一致、未commitの変更
- 原本の欠落・hash の不一致、対象外の対局
- replay の失敗・未解決 > 0・observation の不一致
- 行・対局の件数の不一致、v1形式への射影の不一致
- 現物フラグが段階Cの判定と食い違う
- 旧・新workerの応答の不一致、v1 の再学習・指標・段階Cが再現しない
- worker の異常、上限超過、実行中に入力ファイルが変わった

事前検査で止まった場合は何も作りません。開始後に止まった場合は、`result.json` に `stopped` と理由を残します。VALIDATION は、hash の計算を始めた時点で `opened: true` と記録します。停止後に、再実行・条件変更・追加 seed で補うことはしません。

## 試験

Python 3.14、Arena `265ce05` の環境で、`cargo build --locked` の後にリポジトリ直下で実行します。

```sh
PYTHONPATH=/path/to/lisjong-arena/tests python -B -m unittest -v scripts.test_compare_genbutsu
```

試験は実データを使わず、次を確認します。

- 手作りの判断で、次を確かめます。
  - リーチ者なし、単独・複数のリーチ者、宣言済みのリーチ、共通現物なし、全候補が現物
  - 鳴かれた赤五、宣言後に通った牌を除くこと
  - 段階Cの現物判定との一致、v1形式への射影
- 集計と G 行の LOGO fold を確かめます。
- L1〜L3、V0〜V3 の境界を確かめます。分母が0の場合も含めます。
- Arena の手作り fixture ログ10件で、#1 の run → 段階A → 段階C → 比較の順に通し実行します。
  - 関門を満たさない場合: VALIDATION の行・原本を削除した状態で完走し、materializer に渡るのが TRAIN だけで、`validation.v2.rows` が作られない
  - 関門を満たす場合（試験で強制）: VALIDATION を1回だけ開き、v1 の指標が再現する
- 次の場合に止まることを確かめます。
  - VALIDATION の改ざん
  - identity の不一致（新・旧worker、段階C、`run.json` の VALIDATION）、固定 config 以外の入力
  - v1 の再学習の不一致
  - 上限超過、通知の入れ替わり
