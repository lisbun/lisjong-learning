# lisjong-learning

A Rust-first Mahjong AI focused on playing strength, interpretability, and explainable decision-making.

> **開発場所の変更（2026-12-31）** T1（[Project #155](https://github.com/lisbun/lisjong-project/issues/155)）は2027-01-01に完了した。ここは履歴として残し、新規開発をしない。今後のAI開発は[lisjong](https://github.com/lisbun/lisjong)に集約する（[Project ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)、移行は[Project #175](https://github.com/lisbun/lisjong-project/issues/175)）。

## 目的

RiichiLabの公開牌譜から学習し、強さと人間にとって有用な局面解析・判断説明を兼ね備えた麻雀AIを新規開発する。棋力と解析能力にはそれぞれ独立した価値がある。

- MVP First / Vertical Slice: 少量のデータでも学習・推論・対局・解析が一貫して動くものを作り、利用結果から改善する。
- Rust-first, Python-allowed: Rustを新規実装の第一候補とし、学習・分析や既存資産の利用にPythonが適する場合は選択できる。
- 説明の忠実性: 確定計算、参考予測、実際の行動選択に使った評価を区別する。模倣スコアを和了率や期待値と呼ばない。
- 待ち・手牌・山・放銃・和了・局収支・半荘価値等の解析は段階的に検討する。全能力の完成を最初の対局の前提にしない。
- モデル・MLフレームワーク・共有Encoder・探索方式・crate分割は固定しない。

## 最初のMVP（2026-12-13 完走）

[MVP #1](https://github.com/lisbun/lisjong-learning/issues/1) で、RiichiLabの実牌譜から通常打牌を模倣学習し、保存したモデルをArenaに接続した。対象外の判断は親Policy `placement-aware-speed-call` に委ねる。

- [初回学習](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663333518)では、固定10対局すべてを再構築。TRAIN 8対局・3,536行、VALIDATION 2対局・817行で、再学習したモデルと評価値の一致を確認した。
- [D18結果](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7664092295)（[訂正](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7664125490)を適用）では18半荘・205局を完走し、verify成功。モデル経由はA席の4,516/9,030判断で、そのうち2,751件が親と異なった。3ブロックのDEVELOPMENT結果は改善仮説を選ぶために使い、正式な棋力判定には使わない。

## 関連リポジトリ

- [lisjong-project](https://github.com/lisbun/lisjong-project): 全体戦略、[Learningロードマップ #74](https://github.com/lisbun/lisjong-project/issues/74)、[R1800 #84](https://github.com/lisbun/lisjong-project/issues/84)、[データ利用条件 #86](https://github.com/lisbun/lisjong-project/issues/86)。
- [lisjong](https://github.com/lisbun/lisjong): 既存Heuristic、既存Learning Stable、再利用候補のAI資産。
- [lisjong-engine](https://github.com/lisbun/lisjong-engine): 麻雀ルール・対局エンジン。
- [lisjong-arena](https://github.com/lisbun/lisjong-arena): 対局実行、牌譜再構築、棋力評価。
- [lisjong-play](https://github.com/lisbun/lisjong-play): 人間との対局・UI。

既存コードの一括移管やエンジン・Arenaの再実装は目的としない。既存Stable・稼働botは新規開発によって変更しない。責務は[Project ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)に従う。T1の訓練と推論の意味・解析・説明の記録はここに残し、実行・観測・比較はArena、ルールはengineが担う。AI coreからArenaへの逆依存やprivate実装の無断公開を避ける。

## Policy状態

- **Learning Stable** は既存lisjongのexact L2a M1+R1（[採用記録](https://github.com/lisbun/lisjong-project/issues/127#issuecomment-6743073814)）。既存identityとartifactの管理先を維持する。
- **Learning Development** は未指定。指定・更新・切り戻しはAIが担い、ここに根拠・理由・exact revision、親Policy・設定・教師・データ・モデルdigest等の来歴、未確認・不通過・判定不能の別と該当Issue / PRを残す。Hybridでは親の強さと学習による追加利益を分ける。
- 固定baselineは長期比較用、稼働版は個別承認したdeployment。Overallや自動昇格は運用しない。重要な棋力判断には適合する独立正式評価が必要。Stable変更・学習・実戦の承認は独立して扱う。

初回の実行承認は当該計画に限る。追加の取得・再学習・対局は別途承認を要する。旧ログ・bot・weightへ新条件を広げない。

## 実装と検査

[通常打牌モデル v1](docs/discard-v1.md) はRustの線形モデル（stable / Edition 2024、外部crate依存なし）。Pythonアダプターが対局単位の分割、教師行への変換、親Policyへの委譲、判断記録とworkerの管理を担う。Arenaとの接点は [host.py](adapters/host.py)。[実行記録と手順](docs/initial-run.md)にWSL2環境・固定計画・検証範囲をまとめた。判断時のtraceで候補別の模倣スコアと選択を確認できる。D18の保存集計から個別の候補別スコアは復元できない。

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

[Issue #12](https://github.com/lisbun/lisjong-learning/issues/12) 段階Aの[向聴差の診断](docs/shanten-diagnosis.md)（保存済みTRAIN行の教師とv1の打牌後向聴数の比較）も同じ環境で `python -B -m unittest -v scripts.test_diagnose_shanten` で試験する。段階Cの[可視受入の診断](docs/ukeire-diagnosis.md)は、Arena `265ce05` の `tests` をPYTHONPATHに加えて `python -B -m unittest -v scripts.test_diagnose_ukeire` で試験する。

[Issue #15](https://github.com/lisbun/lisjong-learning/issues/15) の[対リーチ共通現物フラグの比較](docs/genbutsu-comparison.md)（v1 と、共通現物フラグを1特徴加えた v2 の比較。TRAINでのLOGO関門を通った場合だけ開発用VALIDATIONを使う）は、同じく `python -B -m unittest -v scripts.test_compare_genbutsu` で試験する。v2 はオフラインの比較専用で、対局経路（`DiscardPolicy` / `WorkerPolicy`）は v1 のまま。

[Issue #17](https://github.com/lisbun/lisjong-learning/issues/17) の[門前手組みの適用条件 G-v1 と既存TRAINの診断](docs/monzen-gate.md)は、`python -B -m unittest -v adapters.test_monzen_gate` と、Arena `265ce05` の `tests` をPYTHONPATHに加えた `python -B -m unittest -v scripts.test_diagnose_monzen` で試験する。G-v1 はまだ対局経路に接続していない。

[Issue #19](https://github.com/lisbun/lisjong-learning/issues/19) の[同一Gの局所特徴版C0と意味特徴版C2のBC比較](docs/monzen-bc-comparison.md)は、`cargo test --locked`、`python -B -m unittest -v adapters.test_semantic_features adapters.test_process` と、Arena `265ce05` の `tests` をPYTHONPATHに加えた `python -B -m unittest -v scripts.test_compare_semantic` で試験する。C0/C2 はオフラインの比較専用で、対局経路には接続していない。

[Issue #22](https://github.com/lisbun/lisjong-learning/issues/22) の[一人麻雀による門前手組みの最小評価のLearning側](docs/one-player.md)（C2・C0・Eの3方策、共通出口方策X、G判定の解析記録、実行host向けの [host_one_player.py](adapters/host_one_player.py)）は、`cargo build --locked` の後に `python -B -m unittest -v adapters.test_one_player` で試験する。一人麻雀の実行・採点・集計は Arena #637 が持ち、実モデルでの評価はまだ行っていない。

[Issue #25](https://github.com/lisbun/lisjong-learning/issues/25) の[強豪botの教師・データ量・断么九距離1列の比較（S2）](docs/s2-teacher-volume.md)は、`cargo test --locked`、`cargo build --locked` の後に `python -B -m unittest -v adapters.test_process adapters.test_tanyao_features scripts.test_compare_s2 scripts.test_s2_launch` で試験する。lisjong #400 以降の `lisjong` と、Arenaの `src` をPYTHONPATHに加える。C3はオフラインの比較専用で、**実データでの学習と評価はまだ行っていない**。

[lisjong-project #155](https://github.com/lisbun/lisjong-project/issues/155) のT0、[全席復元の費用と行動ごとの成立性の計測](docs/t0-restore-cost.md)は、同じ環境（Arenaの `tests` もPYTHONPATHに加える）で `python -B -m unittest -v scripts.test_t0_inventory scripts.test_t0_stats scripts.test_t0_restore scripts.test_t0_launch` で試験する。実牌譜の計測は、固定した実行票と個別承認があるまで行わない。

[Issue #32](https://github.com/lisbun/lisjong-learning/issues/32)（同じ計画のT1段階B）の[Miai Bの手を小さなNNに教える部品](docs/t1b-teacher-b.md)は、[requirements-torch.txt](requirements-torch.txt) のPyTorch CPU版を加え、`cargo build --release --locked` の後に、同じPYTHONPATHで `python -B -m unittest scripts.test_t1b_rules scripts.test_t1b_fit scripts.test_t1b_run scripts.test_t1b_launch` で試験する。**実牌譜の読込、本物の教師への問い合わせ、本計算は、固定した実行票と個別承認があるまで行わない。**

[Issue #35](https://github.com/lisbun/lisjong-learning/issues/35)（同じ計画のT1段階C）の[聞き直しとやり直しの部品](docs/t1c-asking-again.md)は、標準ライブラリだけで動き、`python3 -m unittest scripts.test_t1c_store scripts.test_t1c_retry scripts.test_t1c_plan` で試験する。T1の実行と結果は[Project #155](https://github.com/lisbun/lisjong-project/issues/155)に記録した。

## 変更の検査

commit前にリポジトリ直下で `python -I scripts/check_tracked.py` を実行する（Python 3の標準ライブラリのみ）。Gitのindex全体を検査し、強制追加された無視対象、通常ファイル以外、バイナリの兆候、LFSポインタ、代表的な認証情報のパターンを拒否する。検出内容やファイル名は出力しない。秘密情報の疑いがあれば送信せず、内容を伏せて報告する。

[CI](.github/workflows/ci.yml) はmain向けPRのheadとmain反映後に同じ検査とfmt・Clippy・テストを実行する。CIは過去のcommitや任意の秘密情報・生データを網羅しない。送信前に変更履歴と内容も確認する。mainへの反映にはPRとGitHub Actionsの `quality` 成功が必要。通常開発のmerge・close・完了後cleanupは [Project #106](https://github.com/lisbun/lisjong-project/issues/106) と [AGENTS.md](AGENTS.md) のレビュー・完了条件に従う。

## 公開範囲

ソースコードと文書を公開して開発する。牌譜・学習データ・学習済みモデルの公開は別判断とし、Issue・PRの添付やActionsログにも含めない。公開に伴うライセンスの新規付与・変更はない。ただし、lisjongへ移す自作のソースコードと文書は、移した先でMITとして公開する（[Project ADR 0014](https://github.com/lisbun/lisjong-project/blob/main/docs/decisions/0014-consolidate-ai-development-in-lisjong.md)）。
