---
name: fast-verify
description: lab-MLMLC の隔離 fast verifier（12ファイル・unittest 105件、1ファイル1グループ）を実行し、結果を AGENTS.md の形式で報告する。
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
4. 新しく作られた run ディレクトリの `summary.md` を読み、以下を報告する（`report.json` は git diff 等を含み大きいので全文を読まない。必要なら `python3 -I -c` でキーを絞って抽出。失敗詳細は `logs/<group>.stderr.txt` を `grep -E '^(FAIL|ERROR):|Error'` で絞る）:
   - 実行コマンド・作業ディレクトリ・終了コード・判定
   - 各グループ（テストファイル）の件数と結果、failure/error/skip の内容
   - `Excluded test methods` 欄の除外メソッドと理由（例: test_phase3 の torch 必須2件）
   - `Excluded tests` 欄の除外テストと理由（実データ・results/・torch が必要で fast では実行しないもの）。これらは未検証として報告し、PASS に含めない
   - snapshot 外で未検証とされた変更（unverified）一覧
   - `Overall:` 行の scope 表記（対象ファイル数・件数・除外数）と、discovery_roots 外で一切カバーされていないテスト（README 記載）があること
   - この PASS は fast profile の範囲のみで、BERT 学習・推論・実データ検証は含まないこと
5. 失敗しても PASS にするためにファイルを削除・stage・変更しない。fast_profile.json も更新しない。
6. `test_file_set_changed` / `test_method_set_changed`（unlisted/missing）や `Dependency signature needs review` が出たら、テストの増減・依存変更でプロファイルの見直しが必要という意味。検証の一環としては直さず、人間に報告してプロファイル更新を別作業として提案する。
