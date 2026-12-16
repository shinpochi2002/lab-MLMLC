---
name: fast-verify
description: lab-MLMLC の隔離 fast verifier（既存 unittest 59件）を実行し、結果を AGENTS.md の形式で報告する。
disable-model-invocation: true
---

# fast-verify

1. 実行前に `git -C "$CLAUDE_PROJECT_DIR" rev-parse HEAD` と `git status --short` を記録する。
2. 次を実行する（GPU・ネットワーク不使用、出力は `~/.local/state/lab-MLMLC-devtools/` の新規 run ディレクトリのみ）:
   ```bash
   python3 /home/nakagawa/.local/share/lab-MLMLC-devtools/run_checks.py --profile fast
   ```
3. 終了コードを必ず記録し、次の対応で判定する:
   - 0 = PASS / 1 = FAIL / 2 = PARTIAL / 3 = NOT RUN
   - PARTIAL や skip を成功扱いしない。グループ単位 PASS と全体 PARTIAL は区別する。
4. 新しく作られた run ディレクトリの `summary.md` を読み、以下を報告する:
   - 実行コマンド・作業ディレクトリ・終了コード・判定
   - 各グループの件数と結果、failure/error/skip の内容
   - snapshot 外で未検証とされた変更（unverified）一覧
   - この PASS は fast profile の範囲のみで、BERT 学習・推論・実データ検証は含まないこと
5. 失敗しても PASS にするためにファイルを削除・stage・変更しない。fast_profile.json も更新しない。
