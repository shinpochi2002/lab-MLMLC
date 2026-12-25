---
name: train-prep
description: BERT 学習ランチャー（run_all_training*.py 等）の本番実行前チェック。dry-run・ディスク・GPU・出力先衝突を確認し、人間が tmux で起動するコマンドを提示する。Claude 自身は --run を実行しない。学習を始めたい・再開したいと言われたときに使う。
argument-hint: "[launcher.py] [--output <dir>]"
---

# train-prep

引数: `$ARGUMENTS`（省略時のランチャーは `scripts/hierarchical_api_selection/run_all_training_fast_v2.py`）

## 絶対ルール
- `--run` や学習スクリプトの本番実行は**絶対に行わない**。起動は人間が tmux で行う（AGENTS.md・各ランチャーの README の方針）。
- 既存出力の削除・移動・上書きを提案しない。容量不足でもチェックポイント削除は提案せず、人間に判断を仰ぐ。
- v1 出力（`phase4_all_training_v1`）を v2 の出力先に指定しない。

## 手順
1. **前提確認**: `git rev-parse HEAD`、ブランチ、`git status --short`。ランチャーの README（例: `scripts/hierarchical_api_selection/RUN_ALL_TRAINING_FAST_V2.md`）を読み、引数と出力先の既定値を確認する。
2. **実行中の学習がないか**: `/usr/bin/python3 -I .claude/skills/train-status/train_status.py` で実行中ランチャーと各 run の state を確認。実行中があれば、ここで止めて報告する。
3. **出力先の状態**: `--output`（既定値はランチャーの `DEFAULT_OUTPUT`）について
   - 存在しない → 新規実行
   - `run_manifest.json` と `progress.json` がある → 再開（resume）。state・completed/total を報告
   - launcher 管理外のディレクトリ → ランチャーが拒否するので、新しい `--output` が必要と報告
   - **注意**: 既存出力に対する dry-run は、完了済みの全モデルの SHA-256 を検証するため数十分〜数時間かかることがある。既に完了済みが多い場合は、実行前にユーザーに確認する。v1-CV（`run_v1_cv.py`）の dry-run は例外で、`completed.json` の数を数えるだけで中身は検証しない（検証は `--run` の再開時）。
   - **v1-CV のみ：秘密情報の確認**（dry-run の前と、`--run` を起動するシェルの両方）。`HF_`・`NVIDIA_` などで始まる環境変数は値ごと manifest とログに残る。次で変数名だけを確かめ、何か出たら値は表示せずに止めて報告する: `env | cut -d= -f1 | grep -E '^(CUDA|CUDNN|CUBLAS|NVIDIA|NCCL|TORCH|PYTORCH|HF|TRANSFORMERS|OMP|MKL)_.*(TOKEN|KEY|SECRET|PASSWORD)'`
4. **dry-run**（GPU では import と CUDA の有無の確認だけを行い、モデルの構築も学習もしない。hook は通過する）。
   `<python>` はランチャーごとに決まっている。dry-run と `--run` で必ず同じものを使う（v1-CV は fingerprint に実行ファイルと全パッケージが入り、違えば再開を拒否するため）:
   - `run_v1_cv.py`（v1-CV）: `/home/nakagawa/lab-MLMLC/.venv/bin/python -I`（`-I` 必須。`--stage folds|final` も必須。worker は同じ Python で起動され、GPU の dry-run は cuDNN の取得のため torch を読み込む）
   - それ以外（新v1 など）: `source /home/nakagawa/venvs/swallow-py312/bin/activate` のうえで `python`
   - いずれもリポジトリのルートで、ランチャーを `scripts/hierarchical_api_selection/...` のパスで指定する（`/train-status` がコマンドラインのパスでランチャーを検出するため）
   ```bash
   cd /home/nakagawa/lab-MLMLC
   mkdir -p ~/.local/state/lab-MLMLC-devtools/train-prep
   <python> <launcher> --dry-run --device cuda:0 [--output <dir>] \
     --plan-output ~/.local/state/lab-MLMLC-devtools/train-prep/plan-$(date +%Y%m%dT%H%M%S).json \
     > ~/.local/state/lab-MLMLC-devtools/train-prep/dryrun-$(date +%Y%m%dT%H%M%S).log 2>&1; echo "exit=$?"
   ```
   ランチャーが `--plan-output` をサポートしない場合は省略する。ログは head/tail だけ読む（805 行のジョブ一覧が出るため）。
5. **plan の読み取り**: `learning_runs`（総 fit 数）、`estimated_all_checkpoint_bytes`、`initial_disk_check`（free / required）、`verified_completed_uids` の件数、`environment`（GPU 名・available・versions）、`gpu_warning`、`fingerprint`。
   - v1-CV のキーは別: 標準出力の `estimate.*`（`jobs`、`stopping_counts`、`gpu_hours_by_es_epochs`、`required_free_bytes`）、`disk_free_bytes`、`output_state`、`completed_markers`（**未検証**の完了マーカー数。「検証済み」と報告しない）、`fingerprint_changes`（最大20件で打ち切り。20件なら他にも変更があり得る）、`environment`。
6. **報告**（表形式）:
   - 対象 HEAD、ランチャー、出力先、新規 or 再開（完了済み件数／総数）
   - 総 fit 数・チェックポイント見積もり・ディスク空き（必要量 = 見積もり×1.1 + 20GiB）
   - GPU の状態、実行中プロセス
   - dry-run の終了コードと PASS／FAIL
   - 懸念事項（容量・fingerprint 不一致・GB10 の capability 警告など）。事実と推測を区別する
7. **起動コマンドの提示**（実行しない）:
   ```bash
   tmux new -s <名前>        # tmux 内なら: tmux new-window -n <名前>
   cd /home/nakagawa/lab-MLMLC
   <python> <launcher> --run --device cuda:0 [--output <dir>]   # <python> は手順4と同じ
   ```
   v1-CV の運用上の注意（ランチャーでは防げないもの）も添える: 同じ GPU で別のランチャー（folds と final、本番とパイロット）を同時に動かさない。再開する前に `pgrep -af common_cv/train_fold.py` と `nvidia-smi` で前回の worker が残っていないか確かめ（`nvidia-smi` だけではスクリプト名が分からないことがある）、残っていれば人間が止めてから再開する。
   最後に、起動後は `/train-status` か `/loop 30m /train-status` で監視できることを案内する。
