# 全805分類器の一括学習

既存Phase 3の `training.run` を分類器ごとの子プロセスで逐次呼び出す。
学習・条件選択・負例抽出・損失・最終再学習・保存形式の実装は変更していない。
この整備作業では本格学習を実行していない。

## ユーザーが実行するコマンド

実行ディレクトリ：`/home/nakagawa/lab-MLMLC`。必要ならユーザー自身で用意したtmux内で実行する。

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -u scripts/hierarchical_api_selection/run_all_training.py --run
```

中断・失敗後も同じコマンドで再開する。デフォルトでは `--run` がなければdry-run。
別のPython・環境・入力・コードへ切り替えると同じ出力への再開を拒否する。
ドライバやPython環境を変更・再構築する機能はない。

## 出力と順序

出力先は `/home/nakagawa/lab-MLMLC/results/hierarchical_api_selection/phase4_all_training_v1/`。

- `launcher.log`：全実行の標準出力とエラーを集約。再開時は追記。
- `run_manifest.json`：固定実行計画・入力/コード/モデルcacheのSHA-256・Python/依存関係・条件。
- `progress.json`：状態、現在のUID、完了数。
- `summary.csv` / `summary.json`：分類器別の進捗・選択lr/epoch/比率・モデルパス。
- `classifiers/<UID>/attempt_0001/stdout.log`：その試行の既存学習ログ。
- `classifiers/<UID>/attempt_0001/artifacts/`：既存runが保存したモデル・checkpoint・ラベル・学習結果。
- `classifiers/<UID>/completed.json`：検証済み完了記録。再開の判断に使用。
- `classifiers/<UID>/attempt_0001/failure.json`：失敗・Ctrl+Cの分類器ID、例外、traceback。
- `pre_attempt_failures.jsonl`：試行ディレクトリ作成前の容量不足・試行上限など。
- `all_completed.json`：全805件の完了記録。

API152個→カテゴリ653個、それぞれUIDの辞書順。同じAPI分類器を16構成分重複学習しない。
分類器間のモデル重みの依存関係はない。GPUはcuda:0を1枚、同時に1分類器だけ。
各分類器の終了後に子プロセスが終了するので、前の分類器のGPUモデルを持ち越さない。

## 保存する研究条件

既存カテゴリ653個（5-fold2、Holdout651）、API152個（CV50、Holdout47、固定設定55）を正式manifestから照合する。
APIの正式データはapi_negative_sampling_v2、カテゴリはclassifier_cv_v1。
APIは生成済み1:1/1:3/1:5を比較し、固定設定55個は既定の比率1・lr2e-5・epoch10。
カテゴリと選択可能なAPIは既存の2学習率・ES・epoch選択を使う。
最大50epoch、patience3、batch8、長さ512、FP32、seed42、Sigmoid>=0.5を維持する。

条件選択はAPI1,278回、カテゴリ1,322回、最終再学習805回の計3,405回。
最終学習は選択条件で全開発データを使用し、BERTから新規初期化する既存runを呼ぶ。
固定Validation100/Test236は学習・条件選択に使用しない。
分割生成、負例再生成、階層再構築、推薦性能評価を呼ぶ機能はない。

APIの実負例比率・不足・group丸めは既存比率JSONに記録され、その参照・hashをmanifestへ保存する。
各runのTrain/Val IDs・重み・比率・loss履歴・選択結果は既存training_results.jsonに保存される。
mappingの1:3/1:5、socialの1:5は負例不足。要求名と実比率の違いを解消する再生成はしない。

## 再開判定

checkpointの存在だけでは完了扱いしない。入力/コード/条件/依存環境のfingerprint、
完了記録、最終モデルの全内容hash、ラベル順、run_manifest、training_resultsを照合する。
全比率×学習率×Foldの結果・Train/Val IDs、既存choose_configによる選択結果、
最終全開発IDs・epoch・新規初期化・保存再ロード検証の記録も確認する。
完了モデルが後から変更・破損していた場合は停止し、黙って上書き再学習しない。

途中失敗した分類器は次の `attempt_0002` に、その分類器の条件選択からやり直す。
Fold途中・epoch途中からの復旧は行わない。成功した他分類器は検証後にスキップする。
完了記録作成前に停止した場合も、その試行を完了と推測せず、新しい試行でやり直す。

失敗した試行も自動削除しない。無制限に増やさないため、既定では1分類器3試行まで。
上限に達したらログを確認する。明示的な `--max-attempts N` で上限を変更できるが、
以前の試行は保持し、容量も再確認する。この引数は学習方式を変えない。

入力・学習コード・BERT cache・数値計算環境が変われば既存完了記録を無条件には再利用しない。
その場合は新しい専用 `--output results/hierarchical_api_selection/<new_name>` を選ぶ必要がある。
既存の別実験ディレクトリや、当ランチャーのmanifestがない既存パスは拒否する。
同じ出力で同時に2つのランチャーを起動するとlockで片方を停止する。

## ストレージと停止

現在の既存方式を維持し、条件ごとに最良checkpointを1個保存する（各epochの保存ではない）。
最終805モデル約353 GB、条件選択分を含め約1.49 TB。
残る分類器について必要容量を見積もり、その110%＋20 GiBの空きを開始前・各分類器前に要求する。
不十分なら学習せず停止する。成功・失敗・過去のcheckpointを削除する機能はない。

Ctrl+Cで現在の子プロセスへSIGINTを送り、終了を待って中断状態を記録する。
応答しない場合のみ、その子を終了させる。別のGPUプロセスを停止する処理はない。
途中成果物は保持する。環境・容量問題を解消後、同じコマンドで再開する。

## dry-runと検証上の限界

`--run` を `--dry-run` に置き換えるとBERTモデルを構築・学習せず、805件・順序・入力・
方式・GPU・容量・条件を確認する。`--plan-output <未使用ファイル>` でJSON計画も保存できる。
dry-runは既存の完了記録があればモデルhash等を読み取り照合するため、大きなモデルの再開確認にはI/Oがかかる。

今回の確認はdry-run、既存単体テスト、新規の合成ファイルによる再開・破損・中断テストまで。
新しい管理層から805件の本格学習を実際に走らせた検証ではない。
既存GPU事前検証では6代表の基本動作に成功したが、全件完走・収束・推薦性能を保証しない。
GB10へのPyTorch compute capability警告は残り、ランチャーは依存環境を自動更新しない。
