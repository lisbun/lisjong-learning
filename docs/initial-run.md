# 初回学習・半荘接続の実行準備

[MVP #1](https://github.com/lisbun/lisjong-learning/issues/1) の通常打牌モデル v1（[契約](discard-v1.md)）を、実牌譜が使えるようになった時点で最小の追加作業で学習・推論・対局へ進めるための準備。**本書は実行承認ではない。** ここまでの検証は合成fixtureだけで、実牌譜の取得・読込、実データでの学習、対局、seed操作、課金は行っていない。

## 1. 構成と検証範囲

| 部品 | 役割 |
| --- | --- |
| [worker.py](../adapters/worker.py) | Rust workerの起動・応答期限・異常時のkill・回収。`WorkerPolicy` は採点processを1判断ずつ直列に使い、親やホストの例外を含むどの失敗でもprocessを止めて再利用しない。`fit_model` は専用の一時ディレクトリで学習し、正常終了後だけ指定先へ新規作成する（上書きしない） |
| [run.py](../adapters/run.py) | 初回学習の固定計画、対局manifestの検査、対局単位の分割、1 pass学習、TRAIN / VALIDATIONの評価、資源・来歴の記録、`verify` による再現確認 |
| [synthetic.py](../adapters/synthetic.py) | 試験とrehearsal専用の合成10対局。手牌は対局IDから決定的に作る（乱数・対局seedなし）。各席にモデル対象の打牌、強制手、リーチ後、鳴き後の打牌を含む |

Python 3.14、[Arenaのpin](https://github.com/lisbun/lisjong-arena/blob/2519dc6ed74e46a1b07e5f5da893db69a12bc91f/pyproject.toml) と同じ lisjong `c0bf758` の `lisjong.policy_contract`・`lisjong.action_vocabulary` がimportできる環境で、リポジトリ直下から実行する。`run.py` と資源制限はLinux（WSLを含む）専用。

```sh
cargo build --locked
python -B -m unittest -v adapters.test_discard adapters.test_process adapters.test_run
cargo build --release --locked
python -B -m adapters.run rehearse /outside/git/rehearsal --worker target/release/lisjong-learning
python -B -m adapters.run verify /outside/git/rehearsal --worker target/release/lisjong-learning
```

実プロセス結合（`test_process`）で確認したこと:

- 合成10対局から作った教師行で実Rustの `fit` を実行し、保存・再読込・SHA-256照合・合法候補の採点と選択・候補別logitと判断経路の記録が一致する。同じ行から同じbyte列のモデルができ、2回の独立した読込で同じ選択とlogitになる。
- 強制手・リーチ後・ツモ牌なしは親Policyへ委譲し、workerへ何も送らない。workerへ送るのはモデル1行と `D1` 要求だけで、要求は自席の手牌・ツモ牌・合法打牌にだけ依存する（他家の点数・場況・ドラ表示を変えても同じbyte列）。
- digest・形式の不一致はprocess起動前に拒否する。教師付き行・不正・過大な要求を受けた実workerは異常終了し、ホストは停止する。workerの強制終了、不正応答（候補・選択・非有限値）、応答期限超過、過大行、異常終了、入力終了後の残留・遅延終了は、親へ代替せずに停止し、processを回収する（Linuxでは未回収の子processがないことも確認）。要求外の出力は次の送信時または終了時に検出して停止する。応答に要求IDがないため、検出より前の1判断が遅れて届いた行を答えとして受け取り得る（実workerは要求ごとに1行だけ返すので発生しない。必要になれば応答に要求番号を加える版を作る）。
- `fit` の期限超過・CPU上限・メモリ上限で子processを止め、出力を残さない。試験は停止理由（期限、SIGKILL、MemoryError）と経過時間まで確認する。メモリ用の子processは上限がなければ有効なモデルを書いて成功し、CPU用は上限がなければ期限で止まり停止理由が一致しないため、どちらも上限が効かなければ失敗する。停止時もworker自身のCPU時間とpeak RSSを記録する。

## 2. 初回実データ学習の計画（承認待ち）

[#1の初回案](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7653566730) を固定値にした。値はすべて `run.py` の `Plan` に保持し、変更は別計画として扱う。`run.json` に計画のSHA-256を記録する。

| 項目 | 固定値 |
| --- | --- |
| 対象 | [#86](https://github.com/lisbun/lisjong-project/issues/86) の新条件（CC BY 4.0）RiichiLabログで、2026-12-13 00:00 UTC以降に終了した四麻・赤あり半荘（`4p-red-half`）。旧ログ・既存の独立評価データと混ぜない |
| 件数・分割 | ちょうど10対局（#1の「最大10対局」を、不足時に実行しない形へ厳格化）。`discard-split-v1`（対局IDのSHA-256順）の先頭2対局をVALIDATION、残り8対局をTRAIN。全席・全局・派生行は元の対局と同じ側 |
| 教師 | 全4席の、Arenaの再構築で合法手と一意に一致した実打のうち、自席ツモあり・リーチ前・全合法手が打牌で2候補以上の通常打牌。強制手は数えるが教師にしない。未解決行は理由別件数を記録し、推測で補わない |
| 学習 | ゼロ初期化から TRAIN を1 pass（分割順、対局内は観測順）、学習率0.05 |
| 記録 | TRAIN / VALIDATION別の教師行数・平均交差エントロピー（nats）・模倣一致率・全候補同点時の参照loss。段階別のwall time・CPU時間（ホスト・回収済み子process）、ホストのpeak RSS、`fit` と採点のworkerそれぞれのCPU時間・peak RSS（exec前のfork元ホストの像を含む上限値）、回収済み子process全体（git・rustcを含む）の最大RSS、開始時の空き容量、実行ディレクトリの容量 |
| 上限 | 全体wall 30分、教師行は各分割2万行以下、`fit` はwall 60秒・CPU 60秒・address space 1 GiB、採点の1応答5秒、ホストpeak RSS 4 GiB、開始時の空き容量1 GiB以上、実行ディレクトリ64 MiB以下。全体wallとホストRSSは対局・行・段階の区切りで検査するため、1回のreplay中は止められない。外側の上限（例: `systemd-run --user --scope -p MemoryMax=4G timeout -s INT -k 60 2100 …`）の下で実行する。時間は内部の30分より長くして内部の停止を先に働かせ、SIGINTで止める |
| AWS・課金 | なし |

**停止条件**（停止したrunは再開しない。追加取得・入替・再分割・条件変更で補わない）: 件数が10でない、manifestの未知項目・重複・型や版の不一致、新条件前の終了時刻、対局ID・内容hashの重複、内容hashと取得物の不一致、replayの失敗・unsupported・観測と確定行の不一致、空の分割、教師行の上限超過、workerの異常・期限超過・不正応答、上記の資源上限超過、未commitの変更、固定値と異なる計画（実データrunでは不可）。入力・出力先・空き容量・作業treeの事前検査で拒否した場合は何も作らず、例外を記録とする。実行ディレクトリの作成後は、どの例外でも `run.json` に `stopped`・理由・それまでの資源を残す（SIGINTによる中断は `interrupted`）。SIGTERM・SIGKILL・OOMで外部から止められると `run.json` は残らず `verify` も通らない。その場合も停止として扱い、外側の終了状態を記録する。

**来歴とmanifest**: 取得担当のホストが `lisjong-learning-game-manifest-v1` を作る。`data_kind`（`riichilab` / `synthetic`）、`source`（提供元・URL・ライセンスとそのURL・帰属表示・変更内容）、`replay`（RiichiEnv版、Arena・lisjongのcommit）、各対局の `game_id`、元データの `content_sha256`、`ended_at` / `acquired_at`（UTC）、`source_ref`、`game_mode`、全席の `teachers`（席とbot IDの対応）を持つ。未知の項目・値、取得時刻が終了時刻より前または未来のものは拒否する。`synthetic` は組込みの合成fixtureと完全に一致する場合だけ受け付ける。帰属表示は #86 の例に実際の変更内容を補って記載する。bot IDは教師選別にだけ使い、推論には渡さない。

**保存と再現**: 実行ディレクトリはGit作業領域の外に新規作成し（既存なら拒否）、`manifest.json`・`train.rows`・`validation.rows`・`model.txt`・`run.json` を置く。`run.json` には計画・manifest・各ファイル・workerバイナリ・adapters各ファイル・lisjong契約ツリーのSHA-256、commitとclean状態、rustc・Python・platform・libcを記録する。`verify` は記録済みのファイルとworkerのdigestを照合し、別の一時ディレクトリで再学習したモデルのbyte一致と評価値の完全一致を確認する。浮動小数点の `exp` はplatformのlibmに依存するため、byte一致の再現は同じバイナリ・同じ環境に限る。生ログ・教師行・モデル・実行結果はcommit・公開・添付しない（公開は別判断）。

**実行手順（承認後）**

1. clean・merged mainのcommitで `cargo build --release --locked`。
2. 承認された方法で対象ログを取得し、Git外に保存してmanifestを作る。
3. 外側の上限の下で、ホストスクリプト（§4）から `run(manifest, replay, out, (worker,))` を1回実行する。
4. `python -B -m adapters.run verify` で再現を確認する。
5. #1 に計画digest・各digest・指標・資源・停止の有無を記録する。データ本体は載せない。模倣一致率は棋力の証拠にしない。

## 3. 実行前に個別承認が必要な事項

1. **取得**: [RiichiEnv Discussion #286](https://github.com/smly/RiichiEnv/discussions/286) の切替の実施と対象ログの実際の提供、取得経路（公式一括配布の有無）・頻度・負荷・キャッシュ方針、10対局の選定規則（内容を見る前に固定する。例: 指定UTC日付の提供一覧順で最初の `4p-red-half` 10件）。失敗時に入れ替えない。
2. **再構築**: RiichiEnv 0.4.12 に対応したArenaのrevision（§4）と、その版で再構築すること。
3. **実行**: 上記の固定値・停止条件（ちょうど10対局への厳格化を含む）、実行環境（Linux / WSL のPython 3.14、Arena環境、外側の上限、AWSなし）、Git外の保存先。
4. **結果の扱い**: 成立性の確認に限り、強者模倣や棋力の結論に使わない。Learning Developmentの指定は別判断。

## 4. RiichiEnv 0.4.12 対応への依存と残作業

0.4.12の互換性検証・対応（三家和の流局表現、槍槓・暗槓国士の応答、`game_uuid`、流局reason・actor、合法手target、連続槓のドラ順、`drawn_tile` の観測修正等）は別担当（Astra）の作業であり、ここでは重複して行わない。Learning側が必要とする接続条件は次のとおり。

- 対応済みArenaの `materialize_game(events, game_id=, target_seats=, game_mode="4p-red-half", decision_observer=)` が、現在の [Arenaの確認版](https://github.com/lisbun/lisjong-arena/blob/2519dc6ed74e46a1b07e5f5da893db69a12bc91f/src/lisjong_arena/riichilab_source_pilot/materialization.py#L1197) と同じ意味の `GameMaterialization`（`supported`・`unsupported_reason`・`rows`・`forced_rows`・`unresolved_reasons`）と、未解決を除き強制手を含む全教師席判断の `MaterializationDecisionObservation`（`game_id`・`actor_seat`・`bot_id`・`decision_kind`・`decision`・`teacher_action`・`legal_action_count`・`is_riichi_declared`）を確定行と同じ順で返すこと。名前・意味が変わる場合は [games.py](../adapters/games.py) の照合を更新してから実行する。
- `decision` はplayer-safeな `DecisionContext` で、`teacher_action` はその合法手と一意に一致すること。0.4.12で扱えない対局はunsupportedとして全体を拒否すること（推測で補わない）。
- 対局IDは `[A-Za-z0-9][A-Za-z0-9._:-]{0,127}` に収まること（`game_uuid` を想定。異なる形式なら検査を見直してから実行）。

対応完了後の残作業は、Arena環境で動く約30行のホストスクリプトだけ: 承認済みmanifestを読み、各対局の生データを `source_ref` から読んで `require_content` でhashを照合し、提供形式に応じてMJAI eventsへ変換して `materialize_game` を呼ぶ `replay(game, observe)` を作り、`run()` に渡す。Arena・RiichiEnv・lisjongのrevisionはmanifestに記録する。提供形式とイベント変換は取得条件の確認後に決める。

## 5. 半荘完走の残作業

[run_policy_hanchan](https://github.com/lisbun/lisjong-arena/blob/2519dc6ed74e46a1b07e5f5da893db69a12bc91f/src/lisjong_arena/lisjong_engine/hanchan.py) は4席のPolicyの `choose_action` を、[selector](https://github.com/lisbun/lisjong-arena/blob/2519dc6ed74e46a1b07e5f5da893db69a12bc91f/src/lisjong_arena/lisjong_engine/policy_selector.py) 経由で `execute_policy` により検証して呼ぶ。`WorkerPolicy` はこの形を満たし、lisjong契約上ツモ牌は手牌に含まれる（`OwnHandState`）。Arena・engine・既存Policyは変更しない。残作業:

1. **呼び出し側（Arena所有）**: 半荘ごと・席ごとに親Policyと `WorkerPolicy` を新規生成し（workerも半荘ごとに起動・回収）、`execute_policy_with_trace` で経路とlogitを記録する小さな開発用入口。Arenaから本リポジトリのadaptersを読む方法（固定commitのcheckoutをpathに置く、またはpackage化して依存に追加する）を決める。依存追加は個別承認。
2. **識別**: workerバイナリ・モデルのSHA-256、本リポジトリ・lisjong・engine・Arenaのcommit、親Policyのidentity、lisjong native wheelを実行前に固定する。
3. **engine入力の確認**: 最初の半荘で、engine由来の `DecisionContext` が赤五・手出し・ツモ切りを正しく区別し、未知の合法手・要求形式で停止することを確認する（現時点では静的確認のみ）。
4. **seed**: [Arenaのseed台帳](https://github.com/lisbun/lisjong-arena/blob/2519dc6ed74e46a1b07e5f5da893db69a12bc91f/docs/seed-registry.md) に従う開発用allocation。正式評価用seedを使わない。

## 6. 最小の開発比較案（実行は別承認）

棋力の判断ではなく、半荘完走・判断経路・費用の確認と次の改善の判断に使う。

| 項目 | 案 |
| --- | --- |
| 比較 | A = 学習モデル + 親Policy（`WorkerPolicy`）、B = 親Policy単体。engine `91af75e`・`RuleSet.default()` 上で、seedごとにArena engine AABBと同じ6配置（AABB、ABAB、ABBA、BAAB、BABA、BBAA） |
| 親Policy | Heuristic Stable `placement-aware-speed-call`（`PlacementAwareSpeedCallPolicy`、Arena pinのlisjong `c0bf758`）。理由: 採用済みのHeuristic Stableで、学習しない鳴き・リーチ・和了・押し引きを任せられる。ML依存とartifactがなく、学習済み要素を含むL2aより追加効果を分けやすい。判断をまたぐ状態を持たない設計のため、同じ判断で親を別instanceで影として呼んでも対局に影響しない。採用時のrevisionとの同一性は主張しない |
| 規模 | 段階0: 1半荘で完走と記録を確認。段階1: 3 seed block = 18半荘。結果を見て規模・条件を変えない |
| 記録 | 完走数と停止理由、合法性（`execute_policy` の検証失敗0件が前提、1件でも停止）、モデル適用率（A席の全判断に対するモデル経路の割合と経路別件数）、親との打牌不一致率（モデル経路で親を影として呼び、牌・手出し/ツモ切りの別に比較）、推論費用（モデル経路の1判断の所要時間の中央値・95%点・最大、worker CPU時間・peak RSS、半荘あたりwall、親の判断時間との比較）、最終点・平均順位のA−B差（seed blockを単位とし区間は参考値）、Arena #439 に従う局単位の和了率・放銃率・平均和了打点・平均放銃失点 |
| 停止 | 例外・期限超過・不正応答・違法手・資源上限で全体を停止し、失敗半荘を除外した集計や追加seedによる救済をしない |

正式な棋力判断は、別途事前固定した独立正式評価で行う。

## 7. 未確認事項

実ログの提供・形式・帰属表示の実物、0.4.12での再構築成功率、実データの教師行数と分布、engine上の完走、推論費用の実測、Windows・macOSでの実行（現在の検証はLinux）。Python試験はlisjongのpinを要するためCIでは実行せず、PRに手元の結果を記録する。
