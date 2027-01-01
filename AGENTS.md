# lisjong-learning

T1（[Project #155](https://github.com/lisbun/lisjong-project/issues/155)）までの学習AIの履歴。**新規開発はしない。** 今後のAI開発は[lisjong](https://github.com/lisbun/lisjong)で行う（[ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)）。

**作業の前に[開発の共通ルール](https://github.com/lisbun/lisjong-project/blob/main/docs/development-rules.md)を読む。** 要点: 予測に相手の手牌や未来を入れない。課金・ランク戦・公開・新しい牌譜や依存の追加は事前承認。秘密情報・牌譜・モデルをcommitしない。mainへ直接pushせず、自動テストの成功後にmergeする。

## 固有の決まり

- 使う部分だけを `lisjong` へMITで移す（[Project #175](https://github.com/lisbun/lisjong-project/issues/175)）。牌譜・学習データ・モデルは移さず、公開もしない。
- 移す前に、ファイルごとに他者のコードや非公開の内容がないことを確かめる。
- 過去の結果・版・識別子を変えない。
- commitの前に `python -I scripts/check_tracked.py`、Rustの変更では `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test --locked` を実行する。
