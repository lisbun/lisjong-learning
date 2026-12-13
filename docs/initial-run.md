# 初回学習・半荘接続の実行記録と手順

[MVP #1](https://github.com/lisbun/lisjong-learning/issues/1) の[通常打牌モデル v1](discard-v1.md) は、WSL2で[初回学習](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663333518)とD18を完了した。実行版はLearning `36f1e59`、Arena `265ce05`、lisjong `c0bf758`、engine `91af75e`。以下は当時の固定計画と実装の記録。**初回の承認は再実行や追加実行には適用しない。**

## 1. 構成と検証範囲

| 部品 | 役割 |
| --- | --- |
| [worker.py](../adapters/worker.py) | Rust workerの起動・応答期限・異常時のkill・回収。`WorkerPolicy` は採点processを1判断ずつ直列に使い、親やホストの例外を含むどの失敗でもprocessを止めて再利用しない。`fit_model` は専用の一時ディレクトリで学習し、正常終了後だけ指定先へ新規作成する（上書きしない） |
| [run.py](../adapters/run.py) | 初回学習の固定計画、対局manifestの検査、対局単位の分割、1 pass学習、TRAIN / VALIDATIONの評価、資源・来歴の記録、`verify` による再現確認 |
| [host.py](../adapters/host.py) | Arena向けの公開interface（`lisjong-learning-host-v1`）。`WorkerPolicy`・`DecisionSummary`・`WorkerError` だけを公開する。Arenaはこのmoduleだけを読む（§5） |
| [synthetic.py](../adapters/synthetic.py) | 試験とrehearsal専用の合成10対局。手牌は対局IDから決定的に作る（乱数・対局seedなし）。各席にモデル対象の打牌、強制手、リーチ後、鳴き後の打牌を含む |

Python 3.14、[Arenaのpin](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/pyproject.toml) と同じ lisjong `c0bf758` の `lisjong.policy_contract`・`lisjong.action_vocabulary` がimportできる環境で、リポジトリ直下から実行する。`run.py` と資源制限はLinux（WSLを含む）専用。

```sh
cargo build --locked
python -B -m unittest -v adapters.test_discard adapters.test_process adapters.test_run
cargo build --release --locked
python -B -m adapters.run rehearse /outside/git/rehearsal --worker target/release/lisjong-learning
python -B -m adapters.run verify /outside/git/rehearsal --worker target/release/lisjong-learning
```

### 環境の構築（Linux / WSL2）

Python環境は本リポジトリでは作らず、ArenaのvenvでArenaのpinと同じlisjongを使う。venv・native wheel・
合成モデルまでの手順は[Arenaの文書](https://github.com/lisbun/lisjong-arena/blob/main/docs/learning-discard-development.md)の
「ローカル環境の構築（Linux / WSL2）」にまとめた（R0はLinux containerで実施。[WSL2構築・合成検証報告](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7662772757)あり）。
本リポジトリ側の要点:

- Rustはrustupのstable（`rust-toolchain.toml`、Edition 2024）。C linker（Ubuntuでは`build-essential`）が要る。
- checkout・モデル・出力はWSLのLinux filesystemに置き、`/mnt/c`等のWindows側driveを使わない。
  Windows側でcloneすると改行変換（`core.autocrlf`）等でbyteが変わり得て、Arenaの束縛（`adapters/`のblob一致）で拒否される。
- Pythonは `-B` で実行する。`adapters/__pycache__` が残ると束縛で拒否されるので、できていれば消す。
- `fit` の資源制限（`resource.prlimit` のCPU時間・address space）は子process単位で、WSL2のVM全体のメモリは
  `%UserProfile%\.wslconfig` の `[wsl2] memory=` で別に決まる。

実プロセス結合（`test_process`）で確認したこと:

- 合成10対局から作った教師行で実Rustの `fit` を実行し、保存・再読込・SHA-256照合・合法候補の採点と選択・候補別logitと判断経路の記録が一致する。同じ行から同じbyte列のモデルができ、2回の独立した読込で同じ選択とlogitになる。
- 強制手・リーチ後・ツモ牌なしは親Policyへ委譲し、workerへ何も送らない。workerへ送るのはモデル1行と `D1` 要求だけで、要求は自席の手牌・ツモ牌・合法打牌にだけ依存する（他家の点数・場況・ドラ表示を変えても同じbyte列）。
- digest・形式の不一致はprocess起動前に拒否する。教師付き行・不正・過大な要求を受けた実workerは異常終了し、ホストは停止する。workerの強制終了、不正応答（候補・選択・非有限値）、応答期限超過、過大行、異常終了、入力終了後の残留・遅延終了は、親へ代替せずに停止し、processを回収する（Linuxでは未回収の子processがないことも確認）。要求外の出力は次の送信時または終了時に検出して停止する。応答に要求IDがないため、検出より前の1判断が遅れて届いた行を答えとして受け取り得る（実workerは要求ごとに1行だけ返すので発生しない。必要になれば応答に要求番号を加える版を作る）。
- `fit` の期限超過・CPU上限・メモリ上限で子processを止め、出力を残さない。試験は停止理由（期限、SIGKILL、MemoryError）と経過時間まで確認する。メモリ用の子processは上限がなければ有効なモデルを書いて成功し、CPU用は上限がなければ期限で止まり停止理由が一致しないため、どちらも上限が効かなければ失敗する。停止時もworkerのCPU時間とpeak RSSを記録する（peak RSSはLinuxではexec前の起動元processの像を含む上限値。§5）。

## 2. 初回実データ学習の固定計画（実施済み）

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

**停止条件**（停止したrunは再開しない。追加取得・入替・再分割・条件変更で補わない）: 件数が10でない、manifestの未知項目・重複・型や版の不一致、新条件前の終了日時・日付、対局ID・内容hashの重複、内容hashと取得物の不一致、replayの失敗・unsupported・観測と確定行の不一致、空の分割、教師行の上限超過、workerの異常・期限超過・不正応答、上記の資源上限超過、未commitの変更、固定値と異なる計画（実データrunでは不可）。入力・出力先・空き容量・作業treeの事前検査で拒否した場合は何も作らず、例外を記録とする。実行ディレクトリの作成後は、どの例外でも `run.json` に `stopped`・理由・それまでの資源を残す（SIGINTによる中断は `interrupted`）。SIGTERM・SIGKILL・OOMで外部から止められると `run.json` は残らず `verify` も通らない。その場合も停止として扱い、外側の終了状態を記録する。

**来歴とmanifest**: 取得担当のホストは新規RiichiLab取得に `lisjong-learning-game-manifest-v2` を使う。既存の秒精度を必須とする `lisjong-learning-game-manifest-v1`（合成fixtureを含む）も従来の契約で検査する。`data_kind`（`riichilab` / `synthetic`）、`source`（提供元・URL・ライセンスとそのURL・帰属表示・変更内容）、`replay`（RiichiEnv版、Arena・lisjongのcommit）、各対局の `game_id`、元データの `content_sha256`、`ended_at` / `acquired_at`（UTC）、v2では `end_date_source`、`source_ref`、`game_mode`、全席の `teachers`（席とbot IDの対応）を持つ。未知の項目・値、取得時刻が確認済み終了日時の下限より前または未来のものは拒否する。`synthetic` は組込みの合成fixtureと完全に一致する場合だけ受け付ける。帰属表示は #86 の例に実際の変更内容を補って記載する。bot IDは教師選別にだけ使い、推論には渡さない。

v2の `ended_at` は確認できたUTC終了日 `YYYY-MM-DD`、分精度 `YYYY-MM-DDTHH:MMZ`、秒精度 `YYYY-MM-DDTHH:MM:SSZ` のいずれか。推測した時刻を保存しない。`acquired_at` は従来通り実際のUTC秒。`end_date_source` は[公式発表 #286](https://github.com/smly/RiichiEnv/discussions/286) の終了UTC日付区分に従う `https://logs.riichi.dev/mjai-logs/YYYY/MM/DD/{game_id}.jsonl.gz` と日付・IDが完全一致すること。ホストは実際の正当な取得・原本hash・UUIDと出所を照合し、取得が終了後であることを確認する。URLの文字列検査だけでは取得や適格性を証明しない。`played_at` の意味が未確定なら終了時刻へ転用せず、元項目名と値を来歴資料に保持する。提供形式・実取得・モードの確認は別途必要。日付／分の下限は順序検査にだけ使い、実際の終了時刻として保存しない。旧条件の日付、日付・ID・URL不一致、未来の取得、未知schemaは拒否する。固定Plan fieldsとdigestは変更しない。

**保存と再現**: 実行ディレクトリはGit作業領域の外に新規作成し（既存なら拒否）、`manifest.json`・`train.rows`・`validation.rows`・`model.txt`・`run.json` を置く。`run.json` には計画・manifest・各ファイル・workerバイナリ・adapters各ファイル・lisjong契約ツリーのSHA-256、commitとclean状態、rustc・Python・platform・libcを記録する。`verify` は記録済みのファイルとworkerのdigestを照合し、別の一時ディレクトリで再学習したモデルのbyte一致と評価値の完全一致を確認する。浮動小数点の `exp` はplatformのlibmに依存するため、byte一致の再現は同じバイナリ・同じ環境に限る。生ログ・教師行・モデル・実行結果はcommit・公開・添付しない（公開は別判断）。

**初回の実行手順（概要）**

1. clean・merged mainのcommitで `cargo build --release --locked`。
2. 承認された方法で対象ログを取得し、Git外に保存してmanifestを作る。
3. 外側の上限の下で、ホストスクリプト（§4）から `run(manifest, replay, out, (worker,))` を1回実行する。
4. `python -B -m adapters.run verify` で再現を確認する。
5. #1 に計画digest・各digest・指標・資源・停止の有無を記録する。データ本体は載せない。模倣一致率は棋力の証拠にしない。

## 3. 初回の個別承認範囲

1. **取得**は[固定10対局](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7662882442)に限定した。公式UTC日付区分による終了日を採用し、先行1件の原本はhash照合して再利用。公開metadata 10件と残り9件の原本を取得した。入替・補充なし。
2. **再構築**: RiichiEnv 0.4.12 に対応したArenaのrevision（§4）と、その版で再構築すること。
3. **実行**: 上記の固定値・停止条件（ちょうど10対局への厳格化を含む）、実行環境（Linux / WSL のPython 3.14、Arena環境、外側の上限、AWSなし）、Git外の保存先。
4. **結果の扱い**: 成立性の確認に限り、強者模倣や棋力の結論に使わない。Learning Developmentの指定は別判断。

## 4. RiichiEnv 0.4.12 と初回専用ホスト

[Arena #628](https://github.com/lisbun/lisjong-arena/issues/628) の互換性対応を使う。Learning側の接続条件は次のとおり。

- 対応済みArenaの `materialize_game(events, game_id=, target_seats=, game_mode="4p-red-half", decision_observer=)` が、現在の [Arenaの確認版](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/src/lisjong_arena/riichilab_source_pilot/materialization.py) と同じ意味の `GameMaterialization`（`supported`・`unsupported_reason`・`rows`・`forced_rows`・`unresolved_reasons`）と、未解決を除き強制手を含む全教師席判断の `MaterializationDecisionObservation`（`game_id`・`actor_seat`・`bot_id`・`decision_kind`・`decision`・`teacher_action`・`legal_action_count`・`is_riichi_declared`）を確定行と同じ順で返すこと。名前・意味が変わる場合は [games.py](../adapters/games.py) の照合を更新してから実行する。
- `decision` はplayer-safeな `DecisionContext` で、`teacher_action` はその合法手と一意に一致すること。0.4.12で扱えない対局はunsupportedとして全体を拒否すること（推測で補わない）。
- 対局IDは `[A-Za-z0-9][A-Za-z0-9._:-]{0,127}` に収まること（`game_uuid` を想定。異なる形式なら検査を見直してから実行）。

[初回専用ホスト](../scripts/initial10.py) はLearningの外側でArenaを利用する。推論側に依存を追加しない。
[固定順](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7662882442)・[日時の決定](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7662988796)に従う。

- 既存の `~/projects/lisjong-run-artifacts/discard-v1-initial-10/source/` を使用。先頭の `acquisition.json` と `raw/<uuid>.jsonl.gz` は固定URL、取得完了UTC、サイズ、SHA-256で照合し、失敗しても再取得しない。
- `acquire` は `source/initial/` を一度だけ作成。公開metadata 10 GETの後、2〜10番の原本のみ9 GETまで。各15秒、直列、応答後2秒以上、1件あたりmetadata 1 MiB、原本16 MiB、redirect・retryなし。失敗時はその場で終了し、作成物を消してやり直さない。
- metadata原文（played_atも含む）と取得URL・時刻・hash等の `receipts.json` をinitial内に保存。公式UTC日付の個別原本を取得した証拠を使い、終了日は2026-12-13。受領時刻はmanifestでUTC秒に切り下げ、詳細は受領記録に保持。
- [四麻rankedの半荘仕様](https://riichi.dev/docs/ranked)、[既存のモード](https://github.com/lisbun/lisjong-arena/blob/265ce0576af423e9a9c8a3cd555a006b9cc10488/src/lisjong_arena/riichilab_source_pilot/dataset.py)、先行1件の赤牌確認を根拠に、各対局のranked・4席・bot ID・UUID・4人分の手牌と照合する。明示modeの矛盾は停止。南入・赤牌の出現自体を選別に使わない。
- `train` はネットワークを使わない。取得時の標準出力のSHA-256で受領記録を照合し、metadataとmanifest、原本hash、MJAI lifecycle、必須UUIDを確認して既存の再構築と学習を呼ぶ。出力は新規の `run/` のみ。再構築失敗1件でも全体停止。既存verifyは保存行から再学習して確認する。

WSL2、両方のcheckoutは承認されたcleanな版を使う。合成検査はArenaの手作りfixtureのみで、外部取得はモック。実行承認前に以下の合成検査まで行える。

```bash
set -euo pipefail
A="$HOME/projects/lisjong-arena"
P="$A/.venv/bin/python"
cd "$HOME/projects/lisjong-learning"
cargo build --offline --release --locked
PYTHONPATH="$A/tests" "$P" -B -m unittest -v scripts.test_initial10
```

**初回限定のコマンド例（実施済み）。** 実行条件は当時の[実行票v1](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663227705)を参照。receiptの出力は取得時に記録し、後から計算し直して置き換えない。

```bash
set -euo pipefail
umask 077
scope=(systemd-run --user --scope --quiet -p MemoryMax=4G)
key=$("${scope[@]}" timeout -s INT -k 60 600 "$P" -B -m scripts.initial10 acquire)
[[ "$key" =~ ^[0-9a-f]{64}$ ]]
echo "$key"
"${scope[@]}" timeout -s INT -k 60 2100 "$P" -B -m scripts.initial10 train "$key"
"${scope[@]}" timeout -s INT -k 60 2100 "$P" -B -m adapters.run verify \
  "$HOME/projects/lisjong-run-artifacts/discard-v1-initial-10/run" --worker target/release/lisjong-learning
```

## 5. 半荘接続（Arena #630）

接続方式は[Arena #630](https://github.com/lisbun/lisjong-arena/issues/630)で確定し、入口は[Arena PR #631](https://github.com/lisbun/lisjong-arena/pull/631)で実装した（Arena側の文書は `docs/learning-discard-development.md`）。依存追加・package化はしない。

- Arenaは、operatorが指定した本リポジトリのclean checkoutをexact commitで束縛する（top-level、`HEAD` == commit、未追跡・変更なし、`git rev-parse HEAD:adapters` を記録）。`adapters/` はdisk上の全fileがcommitのblobとbyte単位で一致する必要があり、`__init__.py`・symlink・余分なfile（`__pycache__` 等）があれば拒否される。本リポジトリの試験は `python -B` で実行する。
- import するのは [host.py](../adapters/host.py) の1 moduleだけで、`INTERFACE_VERSION` と `SUMMARY_SCHEMA` を照合する。workerバイナリとモデルはSHA-256で束縛する。計画時と各半荘の開始時に同じidentityを要求する。
- interfaceの版を上げる変更（公開名・引数・summaryの形や意味）は `INTERFACE_VERSION`・`SUMMARY_SCHEMA` を変え、Arena側の対応と同時に行う。

`host.py` の契約:

| 名前 | 意味 |
| --- | --- |
| `WorkerPolicy(parent, model, model_sha256, command, *, timeout, compare_parent)` | Rust workerを起動し、通常打牌をworkerへ、それ以外を親へ回すcontext manager。抜けるときworkerの正常終了を確かめ、例外時はkillして回収する。`usage` はclose後のCPU秒・peak RSS（`os.wait4` の `ru_maxrss`。Linuxではexec前の起動元processのRSSの最大値が残るので、worker自身のpeakではなく上限値。R0の46〜243 MiBは、各workerを起動した時点までの起動元processのpeakと一致した） |
| `compare_parent=True` | モデル経路でも同じ判断で親を1回呼び、その行動を `DiscardAnalysis.parent_action` に記録する（行動は変えない）。親は全判断でちょうど1回呼ばれる |
| `DecisionSummary` | `execute_policy_with_trace` のtrace sink。判断数、モデル経路の判断数、親との比較数・不一致数（`InternalAction` の不一致。牌と手出し / ツモ切りの別を含む）、経路別件数を `document()`（`lisjong-learning-discard-decision-summary-v1`）で返す |

Arenaの入口は半荘ごと・席ごとに親Policyと `WorkerPolicy` を新しく作り、AABBの6配置で走らせ、局単位record（#439）とは別fileにこのsummaryを保存する。Arenaはsummaryの形と件数（判断数 = Policy呼び出し数など）だけを検査し、意味を再計算しない。

確認済み（Arena PR #631、合成モデル、Linux、試験用seed 20260824、開発・正式seedではない。両リポジトリのrevisionはPRに記録）: 実Rust worker・実親Policy・engineで半荘を完走（placement 0: 5局・約26秒、placement 5: 10局・約49秒）。A席の判断の48〜58%がモデル経路、そのうち52〜63%で親と不一致（合成モデルなので良し悪しの意味はない）。worker CPUは1半荘・1 workerあたり約5〜10 ms。判断時間の席平均はA・Bとも約35〜115 ms / 判断で、大半は親Policy。未回収の子processなし。局recordの保存・読込・局指標の集計まで通る（Arenaのopt-in試験）。

R0 rehearsal（ユーザー承認、Arena main `96f8663`・本リポジトリ main `febd431`、合成モデル、既使用の開発seed 472000の6半荘、Linux container、[実行前の記録](https://github.com/lisbun/lisjong-arena/issues/630#issuecomment-7661712051)・[結果](https://github.com/lisbun/lisjong-arena/issues/630#issuecomment-7661830565)）: 6半荘・62局を完走し、`verify` と局指標の集計まで通った。A席の判断2678件のうちモデル経路1256件、全体329秒、半荘processのpeak RSS 235〜243 MiB、worker CPUは1半荘・1 workerあたり6.6〜15.6 ms。棋力の評価ではない。

赤五・手出し / ツモ切り: engine `91af75e` の投影試験（赤と通常、手出しとツモ切りを別候補にする）、Arenaの対応付け試験、本リポジトリのPython・Rust試験で、engineからworkerまで別候補として保たれることを確認した。R0ではモデル経路の全判断でIDの重なり・不正候補が0件。R0でそうした候補が実際に現れた判断の数は、保存物に候補がないため数えていない。

R0・D18には承認された既使用の開発seedだけを使った。

## 6. 開発比較（実施済み）

Arena #630の入口で、半荘完走・判断経路・費用を確認した。

| 項目 | 案 |
| --- | --- |
| 比較 | A = 学習モデル + 親Policy（`WorkerPolicy`、`compare_parent=True`）、B = 親Policy単体。engine `91af75e`・`RuleSet.default()` 上で、seedごとにArena engine AABBと同じ6配置（AABB、ABAB、ABBA、BAAB、BABA、BBAA） |
| 親Policy | Heuristic Stable `placement-aware-speed-call`（`PlacementAwareSpeedCallPolicy`、Arena pinのlisjong `c0bf758`）。理由: 採用済みのHeuristic Stableで、モデルの対象外の鳴き・リーチ・和了等を任せられる。モデル経路では親の打牌を比較にだけ用いる。ML依存とartifactがなく、学習済み要素を含むL2aより追加効果を分けやすい。判断をまたぐ状態を持たない設計で、親は全判断で1回だけ呼ばれる。採用時のrevisionとの同一性は主張しない |
| 規模 | 段階0（R0、2026-12-12実施・完走、§5）: 合成モデル、1 seed block = 6半荘で、完走と記録 → 保存 → verify → 集計の経路を確認する（#439の既知development入力での確認。差・率を解釈しない）。段階1: 初回学習のモデルで3 seed block = 18半荘。結果を見て規模・条件を変えない |
| D18の記録 | 完走・停止、判断経路、親との不一致、時間・資源、ブロック別の最終点差、平均順位、和了率・放銃率・リーチ率等。利用範囲は§7の訂正を優先する |
| 停止 | 例外・期限超過・不正応答・違法手・資源上限・identityの不一致で全体を停止し、何も公開しない。失敗半荘を除外した集計や追加seed・入替による救済をしない |

モデル経路の1判断ごとの所要時間分布（中央値・95%点）は記録しない。合成モデルでworker CPUが1半荘・1 workerあたり約5〜10 msと小さく、Aの判断時間は親の呼び出しが大半を占めるため。必要になればLearning側でworker往復の時間を記録する版を作る。

正式な棋力判断は、別途事前固定した独立正式評価で行う。

## 7. 実績と未確認事項（2026-12-13）

- [初回学習](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7663333518)ではRiichiEnv 0.4.12で10/10対局を再構築し、unsupported・失敗・未解決は各0。TRAIN 3,536行、VALIDATION 817行。検証側の平均交差エントロピーは1.5512 nats、模倣一致率は52.63%。同一環境での再学習・再採点によるverify成功。この10対局の外での互換性・一般化は未確認。
- [D18結果](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7664092295)（[訂正](https://github.com/lisbun/lisjong-learning/issues/1#issuecomment-7664125490)を適用）はattempt 2で18/18半荘・205局、verify成功。先行STOPは別記録として維持。run wall 879.447秒、worker CPU合計0.321秒。worker単体のpeak RSSは未確認。
- モデル経由はA席の4,516/9,030判断、親との不一致は2,751/4,516件。手出し・ツモ切りの違いも含む。保存集計には個々の候補別logitがなく、不一致の理由や選択の良否は特定できない。3ブロックのDEVELOPMENT結果から棋力の優劣は判定しない。

Python試験はCIで実行しない。lisjongはPython 3.13以上（`typing.TypeIs`）を要し、runnerの標準Python（3.12）では動かない。CIへ入れるには、Python 3.14の導入（`actions/setup-python` の固定）と、lisjong `c0bf758` のsourceを作業treeの外に取得してimport pathへ置く手順が要る。workflowの変更とaction・外部取得の固定の確認を伴うため別作業とし、それまではPRに手元の結果（Python 3.14と3.13）を記録する。
