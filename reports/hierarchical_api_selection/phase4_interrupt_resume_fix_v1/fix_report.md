# 本格学習前：中断・再開処理の最小修正と検証

実施日：2026-10-26。対象HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d`（main）。

## 総合判定

**今回の2点の修正・検証はPASS。本格学習は未実施。** ダミー処理を使った追加9テストと既存35テストはすべて成功し、805分類器のdry-runと重複検査も成功した。今回の中断・再開処理に関する阻害要因は解消した。別セッションによる独立レビューは未実施であり、これを独立レビュー済みとは扱わない。

本格学習の開始コマンドは実行していない。既定の本格学習出力ディレクトリも作成されていない。805分類器すべてでの学習成功・推薦性能・停電時の最新記録の保持を保証する結果ではない。

## 修正ファイルと理由

- `scripts/hierarchical_api_selection/run_all_training.py`：既存構造、JSON構造、保存先、完了判定、学習設定を維持したまま以下を修正した。
  - `exclusive()`：正式ファイルへの直接書き込みを、既存`atomic()`の再利用に変更。既存ファイルがあれば従来どおり拒否する。完了JSONに加えて、この共通関数を使うinvocation等も同じ書き込み方式になる。
  - `atomic()`：同じディレクトリの一時ファイルに全体をJSONシリアライズして書き、flush・ファイルfsync・close後に`os.replace()`。既存のこの処理を維持し、一時ファイル削除失敗で元の例外を隠さず警告するようにした。
  - `read()`：JSON構文・文字コードエラー時に、ファイルを保全して手動確認・復旧が必要である旨を含む例外で停止する。空の完了記録へのフォールバックは追加していない。
  - `defer_sigint()`／`launch_child()`：参照を`None`で初期化し、Popenを例外処理内へ移動。SIGINTを短い生成区間だけ遅延させ、Popenの戻り値を変数に保持した後に元のハンドラへ渡す。生成後・代入前の割り込みでも回収対象の参照を確保する。
  - `stop_child()`：実行中ならterminate、10秒で終了しなければkill、その後wait。終了済みでもwait。回収中の追加SIGINTを遅延させ、元の例外を再送出する。標準出力パイプも閉じる。
- `scripts/hierarchical_api_selection/tests/test_run_all_training_interrupts.py`：今回専用の9テストを新規追加。既存35テストは変更していない。
- この新規報告ディレクトリ：変更前コピー、差分、ログ、dry-run計画、保全検査を保存。既存報告書は上書きしていない。

学習関数、データ分割、教師、モデル、推論、学習条件選択処理は変更していない。

## 必須テストの結果

| 項目 | 結果 | 確認内容 |
| --- | --- | --- |
| A：正常JSON | PASS | Unicode・ネストを含む構造を維持。fsyncがreplaceより先に実行。読み戻し一致。既存ファイルへの再作成を拒否。 |
| B：一時書き込み失敗 | PASS | 7文字の部分書き込み後にOSErrorを注入。既存正式JSONはバイト単位で不変、一時ファイル削除。初回シリアライズ中のKeyboardInterruptでも正式ファイルを残さない。 |
| C：置き換え失敗 | PASS | os.replace失敗を注入。同一ディレクトリの一時ファイルを使用し、既存正式JSONが不変で読み戻せること、一時ファイルが削除されることを確認。 |
| D：不正JSON | PASS | 壊れたcompleted.jsonでrun_planの再開処理が停止。手動確認を促す例外、内容不変、子プロセス起動なし、attempt・progress・全完了記録の作成なし。 |
| E：起動直後の中断 | PASS | 実OS子プロセスを生成したPopenラッパーが、戻り値を返す前に親へ実SIGINTを送信。親終了コード130、子はterminate→waitで回収、親終了後にPIDが存在しない。完了記録なし、進捗はinterrupted。 |
| F：終了遅延 | PASS | SIGTERM無視を設定した実子プロセスのREADYを確認してから同じタイミングでSIGINT。terminate→wait（タイムアウト）→kill→waitを確認。回収済み、親終了後にPIDなし、完了記録なし。テストのみ待機を0.15秒に短縮。 |
| G：通常終了・再開 | PASS | 1件成功後に別分類器を中断。成功済みモデルと完了JSONのバイト列を保持し、再実行でその分類器をスキップ。未完了のみ新attemptで再実行、全完了記録と整合。 |
| 生成失敗 | PASS | Popen自体のOSErrorを同一例外オブジェクトで伝播。参照未取得時に不正な回収を呼ばない。 |

E/Fは独立したダミー親プロセスを使い、親が実際に終了した後にも残留を検査した。親内部では`os.waitpid()`が`ChildProcessError`になることも確認し、単に停止しただけでなく回収済みであることを検証した。対象は一時ディレクトリ内のダミーのみで、本番のモデル・完了記録には触れていない。BERT初期化・GPU学習は行っていない。

実行証跡（`logs/launcher_regression.log`）：

- E：PID 407676、終了値 -15、actions=`[terminate, wait]`、reaped=true、completion_exists=false。
- F：PID 407678、終了値 -9、actions=`[terminate, wait, kill, wait]`、reaped=true、completion_exists=false。

## 回帰テストとdry-run

Python：`/home/nakagawa/venvs/swallow-py312/bin/python`。作業ディレクトリ：`/home/nakagawa/lab-MLMLC`。

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/nakagawa/venvs/swallow-py312/bin/python -m unittest discover -s scripts/hierarchical_api_selection/tests -p 'test_run_all_training*.py' -v
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/nakagawa/venvs/swallow-py312/bin/python -m unittest discover -s scripts/hierarchical_api_selection/api_negative_sampling/tests -v
PYTHONDONTWRITEBYTECODE=1 /home/nakagawa/venvs/swallow-py312/bin/python -u scripts/hierarchical_api_selection/run_all_training.py --dry-run --plan-output reports/hierarchical_api_selection/phase4_interrupt_resume_fix_v1/dry_run_plan.json
```

- 一括実行テスト：25件成功（既存16＋追加9）、2.553秒、OK。
- Phase 3既存テスト：19件成功、1.067秒、OK。合計44件成功、失敗・skipなし。
- dry-run：終了コード0。API 152＋カテゴリ653＝805、UIDの一意数805、重複0。
- API：5-fold等のkfold対象50、holdout47、fixed_config55。カテゴリ：kfold2、holdout651。研究条件は変更していない。
- 計画の条件選択2600回（API1278＋カテゴリ1322）、最終再学習805回、合計3405回を表示。実際の学習は開始していない。
- dry-runではCUDA情報を照会したがモデルを構築・学習していない。NVIDIA GB10を認識し、PyTorchの対応capability上限12.0に対してGPUが12.1である既知の警告は継続。環境の更新・インストールは行っていない。

## 子孫プロセスと限界

現行`api_negative_sampling/training.py`ではTrain/Validation両方のDataLoaderが`num_workers=0`。調査範囲に明示的なsubprocess／multiprocessing生成はなく、今回の本番処理は直接の学習子プロセスを回収する方式を維持した。プロセスグループ一括停止機構は追加していない。将来ワーカーや外部ライブラリの子孫プロセスが追加された場合、その回収は再確認が必要。

SIGINT遅延処理はメインスレッドで実行する現行CLI向け。OSのSIGKILL、デフォルト動作による親のSIGTERM終了、電源断はPythonの例外処理では回収できない。これらの耐性を新設したものではない。OSの回収不能状態まで終了時間を保証するものでもない。

正式JSONの公開は同一ファイルシステムの原子的置き換えで行う。読み手が書きかけJSONを見ることを避け、公開前の失敗では旧正式ファイルを維持する。ファイルfsyncは行うが、親ディレクトリのfsyncは今回追加していないため、停電後の最新ディレクトリエントリの永続性は保証しない。強制終了によって隠し一時ファイルが残る可能性はあるが、正式な完了記録として扱われない。

`exclusive()`の存在確認とreplaceは、一般用途の並行書き込みに対する排他的作成プリミティブではない。現行の完了記録書き込みは既存run lockの下で行われる前提を維持する。外部からの同時書き換えは保証対象外。コードハッシュが変わるため、旧コードで開始したmanifestを新コードに合わせて変更して再開させることはしない。

## 作業ツリーの保全とレビュー状況

作業開始時、対象launcherと既存一括テスト自体が未追跡だった。このため通常のgit diffに加え、変更前コピーとの差分を`source.diff`に保存した。既存の未追跡GPU再検証報告・一括環境報告・README・既存テストは保持した。コミット・push・破壊的Git操作なし。

`preservation_check.json`の結果：既存ファイルのサイズ・mtime・mode・リンク先を作業前と比較し、変更は対象launcherのみ、消失0。報告ディレクトリ外の新規ファイルは追加テスト1本だけ。既存テスト2ファイルのSHA256も作業前と一致。tracked／staged差分は空。データ・モデル・学習結果の変更は検出されていない。

要求との照合と読み取りによる自己レビューは実施した。**別セッションによる独立レビューは未実施。** AGENTS.mdに基づく理解確認では、原子的置き換えと停電時の永続性が同じではない点を説明した。説明後の理解についての再回答は未確認であり、人間の承認済みとは扱わない。

今回の2点の技術検証に基づけばユーザーによる本格学習開始を妨げる新たな問題は確認されなかった。ただし独立レビュー、既知のGPU警告、全件学習の未検証という留保は残る。今回の作業は修正と検証までで終了する。

## 保存した証跡

- `source.diff`、`run_all_training.before.py`：未追跡launcherの変更前後比較。
- `initial_snapshot.json`、`existing_tests_sha256.json`、`preservation_check.json`：既存資産保全の検証。
- `logs/initial_git.json`：開始時のHEAD・ブランチ・Git状態。
- `logs/new_tests.log`：追加テストの初回実行。
- `logs/launcher_regression.log`、`logs/phase3_regression.log`：最終44テストと実子プロセス検証証跡。
- `logs/dry_run.log`、`dry_run_plan.json`：今回のdry-run結果と805分類器計画。
