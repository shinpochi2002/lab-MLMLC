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
   - **注意**: 既存出力に対する dry-run は、完了済みの全モデルの SHA-256 を検証するため数十分〜数時間かかることがある。既に完了済みが多い場合は、実行前にユーザーに確認する。
4. **dry-run**（GPU では import と CUDA の有無の確認だけを行い、モデルの構築も学習もしない。hook は通過する）:
   ```bash
   cd /home/nakagawa/lab-MLMLC && source /home/nakagawa/venvs/swallow-py312/bin/activate
   mkdir -p ~/.local/state/lab-MLMLC-devtools/train-prep
   python <launcher> --dry-run --device cuda:0 [--output <dir>] \
     --plan-output ~/.local/state/lab-MLMLC-devtools/train-prep/plan-$(date +%Y%m%dT%H%M%S).json \
     > ~/.local/state/lab-MLMLC-devtools/train-prep/dryrun-$(date +%Y%m%dT%H%M%S).log 2>&1; echo "exit=$?"
   ```
   ランチャーが `--plan-output` をサポートしない場合は省略する。ログは head/tail だけ読む（805 行のジョブ一覧が出るため）。
5. **plan の読み取り**: `learning_runs`（総 fit 数）、`estimated_all_checkpoint_bytes`、`initial_disk_check`（free / required）、`verified_completed_uids` の件数、`environment`（GPU 名・available・versions）、`gpu_warning`、`fingerprint`。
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
   source /home/nakagawa/venvs/swallow-py312/bin/activate
   python <launcher> --run --device cuda:0 [--output <dir>]
   ```
   最後に、起動後は `/train-status` か `/loop 30m /train-status` で監視できることを案内する。
