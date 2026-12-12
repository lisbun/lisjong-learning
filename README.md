# lisjong-learning

A Rust-first Mahjong AI focused on playing strength, interpretability, and explainable decision-making.

## 目的

RiichiLabの公開牌譜から学習し、強さと人間にとって有用な局面解析・判断説明を兼ね備えた麻雀AIを新規開発する。棋力と解析能力にはそれぞれ独立した価値がある。

- MVP First / Vertical Slice: 少量のデータでも学習・推論・対局・解析が一貫して動くものを作り、利用結果から改善する。
- Rust-first, Python-allowed: Rustを新規実装の第一候補とし、学習・分析や既存資産の利用にPythonが適する場合は選択できる。
- 説明の忠実性: 確定計算、参考予測、実際の行動選択に使った評価を区別する。模倣スコアを和了率や期待値と呼ばない。
- 待ち・手牌・山・放銃・和了・局収支・半荘価値等の解析は段階的に検討する。全能力の完成を最初の対局の前提にしない。
- モデル・MLフレームワーク・共有Encoder・探索方式・crate分割は固定しない。

## 最初のMVP（開発中）

少量の利用条件確認済みRiichiLab牌譜から通常打牌を学習し、合法候補のスコアに基づいて打牌を選び、既存の対局環境で半荘を完走できるAIを第一候補とする。未学習の行動は当面、既存の規則等で補完する。候補別スコアを確認できるようにし、小規模な開発評価で次の改善を決める。

具体的な教師・データ規模・学習方式・接続方法・実行条件はMVPのIssueで判断する。

## 関連リポジトリ

- [lisjong-project](https://github.com/lisbun/lisjong-project): 全体戦略、[Learningロードマップ #74](https://github.com/lisbun/lisjong-project/issues/74)、[R1800 #84](https://github.com/lisbun/lisjong-project/issues/84)、[データ利用条件 #86](https://github.com/lisbun/lisjong-project/issues/86)。
- [lisjong](https://github.com/lisbun/lisjong): 既存Heuristic、既存Learning Stable、再利用候補のAI資産。
- [lisjong-engine](https://github.com/lisbun/lisjong-engine): 麻雀ルール・対局エンジン。
- [lisjong-arena](https://github.com/lisbun/lisjong-arena): 対局実行、牌譜再構築、棋力評価。
- [lisjong-play](https://github.com/lisbun/lisjong-play): 人間との対局・UI。

既存コードの一括移管やエンジン・Arenaの再実装は目的としない。既存Stable・稼働botは新規開発によって変更しない。責務は[Project #75](https://github.com/lisbun/lisjong-project/issues/75)に従う。訓練と推論の意味・解析・説明はここで管理し、実行・観測・比較はArena、ルールはengineが担う。AI coreからArenaへの逆依存やprivate実装の無断公開を避ける。

## Policy状態

- **Learning Stable** は既存lisjongのexact L2a M1+R1（[採用記録](https://github.com/lisbun/lisjong-project/issues/127#issuecomment-6743073814)）。既存identityとartifactの管理先を維持する。
- **Learning Development** は未指定。指定・更新・切り戻しはAIが担い、ここに根拠・理由・exact revision、親Policy・設定・教師・データ・モデルdigest等の来歴、未確認・不通過・判定不能の別と該当Issue / PRを残す。Hybridでは親の強さと学習による追加利益を分ける。
- 固定baselineは長期比較用、稼働版は個別承認したdeployment。Overallや自動昇格は運用しない。重要な棋力判断には適合する独立正式評価が必要。Stable変更・学習・実戦の承認は独立して扱う。

[MVP #1](https://github.com/lisbun/lisjong-learning/issues/1)の設計は文書整合と並行できる。新規取得はHOLD。実際のライセンス切替、終了時刻、帰属、取得負荷、版別再構築、利用範囲と実行承認を先に確認する。旧ログ・bot・weightへ新条件を広げない。

## 現在の状態

[通常打牌モデル v1](docs/discard-v1.md) は、合法候補内での模倣学習・保存・再読込・候補別採点を行う。Rust stable / Edition 2024、外部crate依存なし。既存のArena環境向けに、対局単位の分割・教師行への変換・親Policyへの委譲・判断記録・Rust workerの起動と停止に使えるPythonアダプターと、初回学習の実行スクリプトを用意した（[実行準備](docs/initial-run.md)）。PythonとRustの実プロセス結合、合成10対局での学習・保存・再読込・評価・再現確認まで検証済み。Arenaからは公開interface [host.py](adapters/host.py) だけを読み、Arenaの入口（[#630](https://github.com/lisbun/lisjong-arena/issues/630)、[PR #631](https://github.com/lisbun/lisjong-arena/pull/631)）で合成モデルの半荘完走を確認し、承認を受けて開発seed 472000の合成モデルR0（6半荘）まで完走した。Linux / WSL2の環境構築は[実行準備](docs/initial-run.md)§1。実牌譜の取得と版別replay、実データでの学習、学習モデルでの開発比較（D18）は未実施で、それぞれ個別承認を要する。

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

Pythonアダプターの試験は、Python 3.14で既存Arenaと同版の `lisjong.policy_contract`・`lisjong.action_vocabulary` をimportできる環境（Linux）から、`cargo build --locked` の後に実行する。

```sh
python -B -m unittest -v adapters.test_discard adapters.test_process adapters.test_run
```

## 変更の検査

commit前にリポジトリ直下で `python -I scripts/check_tracked.py` を実行する（Python 3の標準ライブラリのみ）。Gitのindex全体を検査し、強制追加された無視対象、通常ファイル以外、バイナリの兆候、LFSポインタ、代表的な認証情報のパターンを拒否する。検出内容やファイル名は出力しない。秘密情報の疑いがあれば送信せず、内容を伏せて報告する。

[CI](.github/workflows/ci.yml) はmain向けPRのheadとmain反映後に同じ検査とfmt・Clippy・テストを実行する。CIは過去のcommitや任意の秘密情報・生データを網羅しない。送信前に変更履歴と内容も確認する。mainへの反映にはPRとGitHub Actionsの `quality` 成功が必要。通常開発のmerge・close・完了後cleanupは [Project #106](https://github.com/lisbun/lisjong-project/issues/106) と [AGENTS.md](AGENTS.md) のレビュー・完了条件に従う。

## 公開範囲

ソースコードと文書を公開して開発する。牌譜・学習データ・学習済みモデルの公開は別判断とし、Issue・PRの添付やActionsログにも含めない。今回の公開に伴うライセンスの新規付与・変更はない。
