# lisjong-learning

A Rust-first Mahjong AI focused on playing strength, interpretability, and explainable decision-making.

## 目的

RiichiLabの公開牌譜から学習し、強さと人間にとって有用な局面解析・判断説明を兼ね備えた麻雀AIを新規開発する。棋力と解析能力にはそれぞれ独立した価値がある。

- MVP First / Vertical Slice: 少量のデータでも学習・推論・対局・解析が一貫して動くものを作り、利用結果から改善する。
- Rust-first, Python-allowed: Rustを新規実装の第一候補とし、学習・分析や既存資産の利用にPythonが適する場合は選択できる。
- 説明の忠実性: 確定計算、参考予測、実際の行動選択に使った評価を区別する。模倣スコアを和了率や期待値と呼ばない。
- 待ち・手牌・山・放銃・和了・局収支・半荘価値等の解析は段階的に検討する。全能力の完成を最初の対局の前提にしない。
- モデル・MLフレームワーク・共有Encoder・探索方式・crate分割は固定しない。

## 最初のMVP（計画）

少量の利用条件確認済みRiichiLab牌譜から通常打牌を学習し、合法候補のスコアに基づいて打牌を選び、既存の対局環境で半荘を完走できるAIを第一候補とする。未学習の行動は当面、既存の規則等で補完する。候補別スコアを確認できるようにし、小規模な開発評価で次の改善を決める。

具体的な教師・データ規模・学習方式・接続方法・実行条件はMVPのIssueで判断する。

## 関連リポジトリ

- [lisjong-project](https://github.com/lisbun/lisjong-project): 全体戦略、[Learningロードマップ #74](https://github.com/lisbun/lisjong-project/issues/74)、[R1800 #84](https://github.com/lisbun/lisjong-project/issues/84)、[データ利用条件 #86](https://github.com/lisbun/lisjong-project/issues/86)。
- [lisjong](https://github.com/lisbun/lisjong): 既存Heuristic、既存Learning Stable、再利用候補のAI資産。
- [lisjong-engine](https://github.com/lisbun/lisjong-engine): 麻雀ルール・対局エンジン。
- [lisjong-arena](https://github.com/lisbun/lisjong-arena): 対局実行、牌譜再構築、棋力評価。
- [lisjong-play](https://github.com/lisbun/lisjong-play): 人間との対局・UI。

既存コードの一括移管やエンジン・Arenaの再実装は目的としない。既存Stable・稼働botは新規開発によって変更しない。横断責務の正式な更新はProject側で個別に扱う。

## 現在の状態

初期のRust crateのみ。学習・牌譜処理・麻雀の対局機能はまだない。Rust stable / Edition 2024、外部crate依存なし。

```sh
cargo run
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

GitHub連携で初期ファイルを作成した段階であり、実際のRust環境での上記コマンドの確認は未実施。

開発規則は [AGENTS.md](AGENTS.md) を参照。ソースコード、牌譜、学習済みモデルの公開・ライセンス方針は別々に判断する。
