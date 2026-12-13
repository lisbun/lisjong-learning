# 向聴差の診断（Issue #12 段階A）

[Issue #12](https://github.com/lisbun/lisjong-learning/issues/12) の段階Aで、[初回学習](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663333518)の保存済みTRAIN 8対局・3,536行について、教師と[通常打牌モデル v1](discard-v1.md) の打牌を打牌後の向聴数で比べる。[diagnose_shanten.py](../scripts/diagnose_shanten.py) が実装。実データでの実行範囲・上限・判定基準は、Issue #12 の実行票を正本とする。段階B・C（特徴追加・再構築・再学習・対局）はこのコードに含まれない。

## 入力と情報境界

- 読むのは実行ディレクトリの `run.json`・`manifest.json`・`train.rows`・`model.txt` だけ。`validation.rows` は開かない（合成試験では削除した状態で完走させる）。新規の取得・再構築・学習・対局・seed操作はしない。
- 各行の教師ラベルはホストに留める。実Rust worker（`score`）にはモデル1行と、ラベルを除いた `D1` 要求だけを送る。実workerの選択とlogitの整合は既存の `parse_scores` で検査する。
- 行にあるのは自席の手牌・ツモ牌・合法打牌だけ。河・副露・ドラ・点数はない。副露数は手牌枚数（14・11・8・5・2）から決まる。

## 定義

- 向聴数は lisjong（Arena venvのpin `c0bf758`）の [structural_efficiency](https://github.com/lisbun/lisjong/blob/c0bf758d30696296839d67bad9ad4b95b4385651/src/lisjong/structural_efficiency.py) を再利用する。`post_discard_concealed_hand` で実際の牌identityを1枚除き、判断ごとの `StructuralShantenEvaluator` で公開 `calculate_shanten` を呼ぶ。副露なしは通常形・七対子・国士の最小、副露ありは通常形だけ。牌IDから `Tile` への変換は、workerへの符号化（`discard_policy._tile`）の逆写像で作る。
- 合法行動集合 A に対し s(a) は打牌後の向聴数、Δs(a) = s(a) − min_{b∈A} s(b)。Δs = 0 を最小向聴と呼ぶ。
- 教師とv1の選択の関係は、同一行動、同じ牌identityで手出し／ツモ切りだけが違う、同じ基礎牌種で赤／通常が違う、基礎牌種が違う、の4区分。
- 最小向聴候補の複数性は、行動数と、異なる基礎牌種数（赤・通常、手出し・ツモ切りは同じ打牌後の形なので1種）の両方で数える。

## 集計

全体と、TRAINの対局ごと（`run.json` に記録された分割順と各対局の `model_rows` で行を区切る。行自体に対局IDはない）に次を件数・分母付きで出す。

- 教師・v1の最小向聴の件数と率、Δsの合計・平均・分布
- 2×2表: 双方最小、教師のみ最小、v1のみ最小、双方非最小
- 選択の関係4区分、双方最小で基礎牌種が違う件数
- 最小向聴候補の行動数・基礎牌種数の分布、2種以上の件数
- 合法手に同じ牌の手出し・ツモ切りが両方ある件数、同じ色の赤五と通常の五が両方ある件数
- 最小向聴の値ごとの行数と、教師・v1の最小件数

あわせて、既存の `evaluate` でTRAINを採点し直し、`run.json` のTRAIN指標と完全一致すること、診断中のv1選択の一致件数が記録済みの模倣一致率と一致することを確かめる。

## 固定条件

`Config`（`Expected`・`Limits`・`Rule`）は実データを見る前に固定した。どれかを変えると別の診断計画になる。実データの実行は固定 `CONFIG`（SHA-256 `aba71d4d9bce3a79ea4fb047de2485e464e559f0a6c61e5d46ee2465ffdf374a`）だけを受け付け、合成データは試験用の別設定だけを受け付ける。

| 項目 | 固定値 |
| --- | --- |
| 入力identity | #1の記録値: `run.json`、`manifest.json`、`train.rows`、`model.txt`、workerバイナリ、計画のSHA-256。`run.json` の記録・計画とも一致すること。`run.json` に記録したlisjong契約ツリーのdigestが実行環境と一致すること |
| 向聴計算 | lisjong `c0bf758` の `structural_efficiency.py` と `hand_evaluation` の `*.py` ツリーのSHA-256、native API 3。向聴の数値計算はnative拡張が行うが、そのbuildの事前の期待値がないため、native moduleのSHA-256と `SOURCE_REVISION` は記録のみ（照合は実行後に#1の環境記録と行い、事前には強制しない） |
| 対局境界 | `run.json` の対局順・分割が manifest の `discard-split-v1` と一致し、TRAINが8対局・計3,536行、`train.rows` のサイズが記録と一致 |
| 上限 | 全体wall 600秒、ホストpeak RSS 2 GiB（行ごとに検査）、workerの1応答5秒、出力1 MiB |
| 出力 | Git作業領域外の新規ディレクトリに `result.json` だけ。上書きしない |

**続行判断（推奨であって承認ではない。B・Cは別承認）**

- 段階B（向聴差の追加）を提案する条件は、次のすべて: 教師のみ最小が全行の5%以上、教師とv1の最小向聴率の差が3ポイント以上、TRAIN 8対局のうち6対局以上で教師の最小件数がv1より多い（同数は数えない）。
- Bを満たさない場合、双方最小で基礎牌種が違う行が10%以上なら同向聴内の改善（受入、段階C）を候補に、そうでなければ守備・データ・その他を候補にする。
- 非最小向聴は守備・打点を意図した選択でもあり得る。誤打として数えない。

**停止条件**: identity・digest・対局境界・行数の不一致、未知の形式（不正な要求、合法手外の牌、ツモ切りの牌が手牌のツモ牌でない等）、workerの異常・期限超過・不正応答、TRAIN指標の再採点不一致、上限超過、Git作業treeの未commit変更。事前検査で止まった場合は何も作らない。出力ディレクトリの作成後は、どの例外でも `result.json` に `stopped` と理由・それまでの資源を残す（SIGINTは `interrupted`）。停止後は再実行・条件変更で補わない。

## 試験

Python 3.14、Arena venvと同じlisjong（native拡張を含む）で、`cargo build --locked` の後にリポジトリ直下から実行する。合成10対局の教師行と実Rust workerを使い、実データを読まない。

```sh
python -B -m unittest -v scripts.test_diagnose_shanten
```

手作りの手牌での向聴差と候補の重複除外、lisjong の `evaluate_post_discard_hands`（PolicyInputから計算）と保存行からの計算の一致、不正な要求の拒否、集計と判定規則の境界、workerへラベルが渡らないこと、`validation.rows` なしでの完走、identity不一致・途中停止時の扱いを確認する。
