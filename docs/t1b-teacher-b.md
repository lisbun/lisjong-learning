# T1 段階B：Miai Bの手を小さなNNに教える

lisjong-project #155 のT1（learning-bot）。計画は同Issueの comment 7965132332（v3）と 7965360141（v3.1）、実行票は comment 8093622016（v2）と 8127153831（改訂。レビューの補足 8127188633 を含む）。教師は「Miai Mahjong by nanomena（mikiri v2612）」。

**実牌譜の読込、本物の教師への問い合わせ、本計算は、最終版の実行票とユーザーの承認があるまで行わない。** 1回目（承認③-2、2026-12-27）は `ask-rest` で止まり、SELECTは開いていない。次は承認③-4。使えるのは合成の半荘と偽の教師だけ。学習したモデルは、Miaiの派生モデルとして記録し、独自版の成果に数えない。教師に近いことは、強いことの証拠ではない。

## 分担

牌譜から1席分の行を作り、教師に聞き、答えを検査して記録するのはArena（`lisjong_arena.miai_teacher.log_answers`）。記録には、判断の位置、返答、候補ごとの確率だけがある。範囲、特徴、正解の作り方、学習、採点、判定はこのリポジトリが持つ。ArenaはLearningに依存しない。

| ファイル | 役割 |
| --- | --- |
| [t1b_plan.py](../scripts/t1b_plan.py) | 固定した大きさ・順番・上限、残り時間の式と費用の値。標準ライブラリだけ |
| [t1b_scope.py](../scripts/t1b_scope.py) | NNに任せる行動の範囲（v3.1 §1）。標準ライブラリだけ |
| [t1b_stats.py](../scripts/t1b_stats.py) | CE、一致、区間、判定、報告。標準ライブラリだけ |
| [miai_inputs.py](../adapters/miai_inputs.py) | 候補と入力の列。学習と対局で同じもの |
| [t1b_data.py](../scripts/t1b_data.py) | T0・S2との照合、教師への並列の問い合わせ、答えと判断の結合 |
| [t1b_fit.py](../scripts/t1b_fit.py) | PyTorchのNNと線形の学習、モデルのファイル、Rustとの照合 |
| [neural.rs](../src/neural.rs) | 対局用の推論。`lisjong-learning score-neural` |
| [t1b_run.py](../scripts/t1b_run.py) | 7つの手順。SELECTを開く唯一の入口 |
| [t1b_launch.py](../scripts/t1b_launch.py) | 外側からの起動と監視 |
| [t1b_fixture.py](../scripts/t1b_fixture.py) | 合成の入力、通し稽古、費用の計測 |

## 入力とモデル

- 共通の350列はlisjongの `build_player_safe_feature`。手番用の候補はL2aのM1（90列）に立直の1列を足した91列、応答用はL2aのR1（95列）。
- 立直の候補は、合法な宣言牌だけから、受入が最も多い牌（同じなら行動の番号が小さい牌）の行を写し、最後の列を1にする。教師・牌譜・親の選択は使わない。
- 槓が範囲に残った時は、槓の列がないので止まる。
- NN：`relu(A·共通 + b + C·候補)` に出力の1層。重みはf32、点の計算はPyTorchもRustもf64で行う。
- 線形（基準）は候補の列だけ。L2正則化1e-4、減衰つきNewton法で、勾配の最大が1e-6以下になるまで解く。
- 学習は、1本1スレッド、4並列。同じ初期値と入力なら、同じbyte列の重みになる（試験で確認）。

## 教師が挙げない立直

RiichiEnvとMiaiでは、立直を合法とする条件が1つ違う。待ち牌を4枚とも自分の手牌と暗槓で使い切る宣言牌を、Miaiは挙げない。Arenaがこの形だけを見分けて確率0を補い、`supplied` に印を残す（Arenaの `docs/miai-teacher-connection.md` §8）。ほかの食い違いは、すべて止まる。

- 判断は除かず、TRAINもSELECTも同じ変換で使う。範囲の規則、立直の機会と非選択の数え方、判定は変えない。
- 特徴と親の宣言牌は、今までどおり合法な宣言牌の全部から決める。印も、教師が挙げた牌も、モデルの入力に使わない。
- 0は変換の規則で、「教師が立直を確率0と評価した」という意味ではない。
- `taught` は、復元した手牌から補う牌を計算し直して印と比べる。`saved` は、保存した記録が、渡した行と教師の生の答えから作り直せることを確かめる（`learn`・`select`・`verify` のどれでも通る）。
- 報告：全部を挙げなかった判断（`all`）と、一部だけの判断（`part`）を分け、`learn` と `select` の記録に件数と卓数、`result.json` に問い3への寄与（ポイント）を出す。判定には使わない。`part` では、教師が残りの牌で立直することもある。

## 手順

| 手順 | すること |
| --- | --- |
| `check` | 版・ハッシュ・設定・上限の確認。乱数の重みで、PyTorchとRustの照合。牌譜は開かない |
| `restore` | TRAIN 140卓の復元と、T0の記録（全席の件数、161席の判断のdigest）との照合 |
| `ask-first` | 最初の10卓を教師に聞く |
| `ask-rest` | 残りの130卓。TRAINの40席は、続けてもう一度聞き、全行が同じことを確かめる |
| `learn` | 範囲、特徴、学習、線形、取り分けた卓での全NNのRustとの照合、重みの確定（`frozen.json`） |
| `select` | SELECTの開封、S2の39席との照合、教師への問い合わせ、全モデルと親の採点、判定 |
| `verify` | 保存物だけからの計算し直し。牌譜は開かない |

**`seat`（本計算の前の、1席の確認）**：7つの手順とは別に、`t1b_launch seat` が、TRAINの決めた1席だけを教師に聞く。決めた位置で立直だけが全部欠け、ほかの判断が全検査を通れば合格。席を書いたファイルのSHA-256は `t1b_plan.SEAT_TARGET` に固定し、中身は公開しない。出力（`out/t1b-seat`）と時間・容量は本計算と別に数え、答えは本計算に使わない。`run` は、同じ版・教師での合格の記録がなければ始まらない。

**止まった席の記録**：教師に聞く途中で止まると、ほかの席を取り消す前に、対局・席・位置・合法手・教師の生の答えを `answers/*.stop.json` に書いて確定する。取り消された席には作らない。手元だけに残し、公開しない。

各手順は `started-*.json` を最初に、`step-*.json` を最後に書く。前の手順が終わっていないか、一度でも始めた手順は動かない。失敗はすべて停止で、やり直しはない。

**SELECTの守り**：`select` だけが `open_select` を通る。`learn` は、確定した `frozen.json` のSHA-256を返し、起動役がそれを出力の外で覚えて `select` と `verify` に渡す。渡された値と違うファイルでは開かない。さらに、残した行動とNNの種類が合うこと、幅とepochが記録した誤差の曲線から計算し直した値と同じこと、全モデルのSHA-256、教師の同一性を確かめる。その後、`select-opened.json` を新しいファイルとして書き、ファイルとディレクトリをディスクに確定させてから、初めて原本に触れる。印も、採点に使う重みも、判定も、同じ確定内容に結び付ける。印が既にあれば、正常に終わったかどうかによらず拒む。SELECTを読むほかの関数も、同じ実行のprocessが書いた印がなければ止まる。TRAIN用の読み手は、SELECTの卓を知らない（T0の `Raws`）。

**範囲を決める時の数え方**：復元した「選ぶ余地のある判断」の全部。宣言の直後の行（宣言牌を切る判断）は最初から除く。復元できなかった判断は行動の種類が分からないので、どの種類にも1件として数え、最初に1回だけ5%と比べる。復元できなかった行の答えは、合法手とだけは比べられないが、候補の形・確率・返答との一致と、立直を選んだ時の宣言の行は、ほかの行と同じに調べる。

**`verify` が見るもの**：採点した判断だけでなく、TRAINとSELECTの全704席。答えとやり取りのファイルが過不足なくあること、各手順が記録したSHA-256と同じこと、答えの宣言牌・確率・補った印が、やり取りから作り直した値と同じことを確かめる。

## 時間と資源

メモリは、起動役・手順・教師を合わせて12 GiB、swapは0。`t1b_launch` は最初に自分を256 MiBのscopeへ移し、手順ごとに7,936 MiBのscope（Python・PyTorch・Rustの合計）を1つ作る。教師は1つ1 GiBの別serviceで、4つまで。手順は起動役に、教師は手順に連動して止まる。教師は、Arenaの隔離の中で動き、通信できない。Python側は、通信しようとしたら止まる。

8時間はRAW時計で測る。`ask-rest`・`learn`・`select` の前に、使った時間＋残りの見込み×1.2が8時間を超えるなら始めない。電源につながっていなければ始めない。

20 GBは、出力と `evidence` の記録の合計で数える。最後の記録のために1 MiBを空けておく。手順の実行中も2秒ごとに見て、超えたら止める。時間と容量は、各手順の回収が終わった後と、最後の記録を書いた後にも、容量、時計の順に確かめ、超えたか、読めなければSTOPにする。

結果を示すのは `evidence` の `launch.json` だけである。全手順が終わっても、まず `UNCONFIRMED` と書く。最後の確認を通った時だけ、PASSの記録を別名で書いてディスクに確定させ、もう一度確かめてから、名前の付け替えで差し替える。付け替えが最後の操作で、その時間は自分では測れないので、8時間のうち最後の10秒を充てる。途中で止まれば、STOPか `UNCONFIRMED` が残る。`launch.json.unconfirmed` は結果ではない。

教師以外の費用は `t1b_fixture measure` で測る。合成の半荘の特徴を、本番と同じ約12万判断まで複製し、本番の幅のNNを4並列で動かした実時間。値は `t1b_plan.COSTS` に置く。

2026-12-26に2回測り、大きい方を切り上げた。

| 項目 | 1判断あたり（4並列の実時間） |
| --- | ---: |
| 復元と、答えとの結合 | 0.55 ms |
| 特徴 | 7.5 ms |
| 親の1手（立直の時は宣言牌も） | 20 ms |
| 12本のNNの採点とRustとの照合 | 1.8 ms |
| 学習1 epoch（取り分けた卓の採点を含む） | 手番用：幅256で16 µs、幅1,024で60 µs。応答用：7.5 µs、30 µs |
| 線形 | 70 µs |

判定の計算は1回約2秒で、`verify` は余裕を見て60秒とする。TRAINが約12万判断なら、`learn` は約42分、`select` は教師を除いて約18分。教師は実行票の約2.5時間の見込みで、`ask-first` の後に測り直す。

メモリは、小さい合成データの通し稽古で最大約1.5 GB。本番と同じ大きさの学習は、4 processのそれぞれが約0.8 GBで、その多くは共有の入力ファイルだった。

## 段階Cへの申し送り

- `PolicyInput.round.live_wall_tiles_remaining` は、牌譜の復元（RiichiEnv）では王牌の14枚を含む数、engineの接続では含まない数である。NNは復元側の数え方で学ぶ。対局で使う前に、必ず同じ数え方に合わせる。合わせないと、共通の350列の1つが、学習と対局でずれる。
- 対局でも `miai_inputs.encode` を使う。立直の列には、合法な宣言牌の一覧が要る。

## 試験

```sh
uv pip install --no-deps -r requirements-torch.txt \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
cargo build --release --locked
export PYTHONPATH=<arena>/tests
python -B -m unittest scripts.test_t1b_rules scripts.test_t1b_fit scripts.test_t1b_run scripts.test_t1b_launch
python -B -m scripts.t1b_fixture build ROOT        # 合成の10半荘（各3局）
python -B -m scripts.t1b_launch rehearse HOME --fixture ROOT --seat
python -B -m scripts.t1b_launch rehearse HOME --fixture ROOT
python -B -m scripts.t1b_fixture measure ROOT      # rehearse の後
```

CIで動くのは `test_t1b_rules`（標準ライブラリだけ）とRustの試験。ほかはPyTorch、Arena、systemdが要るので、手元で動かして結果をPRに書く。