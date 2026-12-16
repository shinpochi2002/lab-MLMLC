# Phase 4 全805分類器 一括学習環境の整備報告

作成日：2026-10-22 JST。対象HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d`。**準備・dry-run・学習なしテストはPASS。本格学習は開始していない。**

## 作成ファイルと再利用

- [run_all_training.py](/home/nakagawa/lab-MLMLC/scripts/hierarchical_api_selection/run_all_training.py)：805件の列挙・保護・逐次プロセス実行・ログ・再開・集計だけを担当する管理スクリプト。
- [test_run_all_training.py](/home/nakagawa/lab-MLMLC/scripts/hierarchical_api_selection/tests/test_run_all_training.py)：合成ファイルとモックによる学習なしの中断・再開・破損拒否テスト。
- [RUN_ALL_TRAINING.md](/home/nakagawa/lab-MLMLC/scripts/hierarchical_api_selection/RUN_ALL_TRAINING.md)：実行・出力・停止・再開・制限の手順書。
- 本報告ディレクトリ：実行計画、dry-runログ、既存/新規テストログ、入力hash、既存ファイル保護記録。

既存学習・推論・データ・モデル・過去結果の変更は0件。既存CLIは1分類器ずつの実行で、全805件の列挙・再開を管理する入口がなかったため、管理層だけを追加した。既存training.runを子プロセスからそのまま呼び、train_one、choose_config、loader、safe_weights、ES、epoch選択、最終再学習、checkpoint/model/label保存を再利用している。新しいBERT学習ループ・選択規則・負例生成方式は実装していない。

子プロセス内ではtrain_oneの呼出しにログ文脈を付ける薄いラッパーを使用し、元関数へ同じ引数を渡す。Fold・ratio・lr・selection/finalを表示し、epoch・Train/Val lossは元コードのJSONログをそのまま利用する。前回の計測で使ったstdout差替えやモデル/optimizer hookは使用しない。

## 全805件と学習処理の接続

| 対象 | 分類器数 | 方式 | 条件選択の学習回数 | 最終再学習 |
| --- | ---: | --- | ---: | ---: |
| API | 152 | CV50・Holdout47・fixed_config55 | 1,278 | 152 |
| カテゴリ | 653 | 5-fold2・Holdout651 | 1,322 | 653 |
| 合計 | 805 | 保存分割を維持 | 2,600 | 805 |

API152個→カテゴリ653個、各UID辞書順で固定。全805 UIDを保存階層と909 API/152カテゴリのcatalogへ照合し、欠落・重複・固定出力順の不一致は0。カテゴリ21,907サービス、API正例4,855サービスの元件数も確認する。APIを16構成分重複して数えていない。

既存API比率1/3/5、lr2e-5/3e-5、最大50epoch、patience3、batch8、max_length512、FP32、seed42、閾値>=0.5を維持。固定設定55件は既定ratio1・lr2e-5・epoch10をそのまま使う。最終学習は選択条件で全開発データを使用し、BERTから新規初期化する既存runへ接続する。固定Validation100/Test236は学習・選択に使用しない。

元データを変更しないので、mappingのratio3/5・socialのratio5にある負例不足も維持する。要求/実負例数・実比率・不足は既存比率JSONを参照し、入力hashとパスをrun_manifestに保存する。各分類器のtraining_resultsには全runのID・重み・history・選択条件が保存される。本報告のexisting_negative_shortages.jsonにも現在の6行（選択Fold/最終各3条件）を記録した。

## dry-runの実施結果

確定版のコマンドは `--dry-run --plan-output reports/hierarchical_api_selection/phase_4_training_launcher_v1/verified_plan.json` として実行した。戻り値0。805件の実行順、方式、Fold、比率、元入力、出力先、CUDA認識、容量、既存コード/入力hashを検証した。BERTモデルは構築せず、学習入口を呼んでいない。

- GPU：NVIDIA GB10、利用可能=True。
- 計画：条件選択2,600＋最終805＝3,405回。
- 既存方式で全checkpointを保持する見積もり：1,491,473,705,144 byte（約1.491 TB）。
- 要求する空き：110%＋20 GiB、計1,662,095,912,139 byte（約1.662 TB）。
- 取得時の空き：3,082,197,966,848 byte（約3.082 TB）。
- 最終fingerprint：`9d4501235b7d4311727b24385da704ddfa9b4b9b009d67c4e09506d7a6e44664`。
- 本格学習用出力ディレクトリは未作成。

確定計画は[verified_plan.json](verified_plan.json)、ログは[verified_dry_run.log](logs/verified_dry_run.log)。先行確認のdry_run_plan/final等は上書きせず保持したが、確定版はverified_planを参照すること。

## 中断・再開・成功判定

モデルが存在するだけでは完了とみなさない。completed.json、実験fingerprint、モデル全内容SHA-256、固定ラベル順、run_manifest、training_results、全条件/Foldの有無と保存Train/Val IDs、既存choose_configによる選択再照合、最終全開発IDs/epoch/初期化、既存の保存再ロード・旧推論互換検証記録を確認してからスキップする。

失敗・Ctrl+CはUIDと例外を保存して停止し、試行を残す。再実行時は完了済みを保護し、未完了分類器の選択処理から新しいattemptディレクトリでやり直す。Fold/epoch途中の完全復旧は新設していない。完了記録前の停止は完了と推測せず再試行する。

データ・コード・BERT cache・Python/依存バージョン・数値計算環境などのfingerprintが変わった場合や、成功モデルが破損している場合は停止し、過去モデルを上書きしない。別実験の既存ディレクトリも拒否する。同じ出力への並行ランチャーはlockで拒否し、分類器は常に逐次実行する。

失敗試行の無制限保存を避けるため、既定では1分類器3試行まで。過去試行の削除はしない。上限で停止した場合、ログ確認後にユーザーが明示的にmax-attemptsを増やす運用。容量不足も開始前・各分類器前に停止する。

## テストと互換性

新規16テスト・既存Phase 3の19テストが全件PASS、失敗/skip0。新規テストは以下を確認した。

- 実805分類器の一意列挙と3,405回の計数。
- API/カテゴリ両方のworkerが既存runを正しい引数（smoke=False、比率制限なし）で呼ぶこと。学習関数はモック。
- checkpointだけでは完了としないこと、成功後の再開では同じモデルを再作成しないこと。
- モデル破損、ラベル順変更、fingerprint変更、選択条件不一致、Fold不足、最終データ不足、smoke結果の拒否。
- 失敗後に成功した前分類器をスキップし、失敗した分類器だけattempt_0002へ進むこと。
- Ctrl+C記録、容量不足、試行上限、並行lock、symlinkによる出力先逸脱の拒否。
- --runなしの入口がrun_planを一度も呼ばないこと。

再開テストは小さい合成ファイルによる管理ロジック検証で、BERTの実学習・実モデル作成を伴わない。既存19テストの小型合成モデル・メモリ上の分割/負例helper検証も、正式データの再生成や本格BERT学習ではない。保存形式・実GPUの既存推論互換性は前回Phase 4 GPU再検証の実績を参照し、今回新しい管理入口から本格モデルを生成して確認したとは主張しない。

ログ：[新規16件](logs/launcher_tests_verified.log)、[既存19件](logs/existing_phase3_tests.log)。構文・報告リンク・確定計画hashも点検した。

## 保存・ログ

既存runの各条件の最良checkpoint＋最終モデルを維持し、保存policyは変更していない。各epochを全保存する方式ではない。必要容量に余裕があるため、今回不要な保存方式変更を加えていない。過去モデル・checkpointの削除、整理・圧縮は行わない。

標準出力とlauncher.logへUID・完了数/805・方式・Fold・ratio・lr・epoch・Train/Val loss・成功/失敗を記録。試行別stdout.logも保存する。summary.csv/JSONで各UIDの状態、選択lr/epoch/ratio、選択条件の平均Validation loss・micro-F1、モデル容量/パスを一覧化する。これらの開発指標を固定評価・推薦性能と呼ばない。

最終モデル805個が完了したときだけall_completed.jsonを作成する。progress/summary等の管理メタデータは更新するが、成功モデル・completed.json・過去attemptは置換しない。

## 本格学習開始前の残事項

1. GB10へのPyTorch compute capability警告は残る。前回の代表GPU検証は成功したが、依存環境を自動更新せず警告を実行ログへ残す。
2. 今回は管理スクリプトのdry-run・学習なしテストまで。805件の実学習完走、全FoldのGPU動作、長時間収束・推薦性能は未検証。
3. 約1.49 TBの保持方針を維持する。失敗試行も残るため、実行中の容量低下時は停止し、ユーザーが確認する。
4. 別セッションの独立レビューは未実施。同じ実装セッションの自己点検・テストを独立レビュー済みとは扱っていない。
5. AGENTS.mdの理解度確認を1問提示したが、本報告作成時点で未回答。これを実験承認済みや理解確認済みとは扱わない。

既存15,584ファイルのmetadata変更0、入力/コード1,499hash照合一致。追跡ファイルの差分0。既存モデル全体のビット単位hash監査ではないが、モデルを変更するコマンドは実行していない。Git commit/push、GPU環境再構築、固定評価、データ/分割生成、本格学習、tmux作成も実施していない。

## ユーザーが実行するPythonコマンド

作業ディレクトリ：`/home/nakagawa/lab-MLMLC`。既存仮想環境を使用する。必要ならユーザー自身が用意したtmux内で実行する。

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -u scripts/hierarchical_api_selection/run_all_training.py --run
```

ログ保存先：`/home/nakagawa/lab-MLMLC/results/hierarchical_api_selection/phase4_all_training_v1/launcher.log`。
中断・失敗後も同じコマンドで再開でき、完了済みモデルは検証後にスキップする。今回はこのコマンドを実行していない。
