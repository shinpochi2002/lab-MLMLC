---
name: train-status
description: 実行中・中断した BERT 学習 run（results/hierarchical_api_selection/*/progress.json）の進捗と異常（NaN/inf loss、CUDA OOM、例外、停止、再試行、ランチャーの消失、ディスク不足）を読み取り専用で確認する。学習の様子・進み具合を聞かれたとき、または /loop で定期監視するときに使う。
argument-hint: "[run名] [--all] [--watch]"
---

# train-status

読み取り専用。学習の再起動・停止・ファイル変更はしない（再開コマンドの提示はしてよい。実行は人間が行う）。

## 実行
```bash
cd /home/nakagawa/lab-MLMLC
/usr/bin/python3 -I .claude/skills/train-status/train_status.py $ARGUMENTS
```
- 引数なし: complete 以外の run と、24 時間以内に更新された run を表示
- `--run <名前>`: 特定の run だけ（繰り返し指定可）／`--all`: complete を含めて全部／`--json`: 機械可読
- 終了コード: 0 正常 / 1 異常あり / 2 対象なし / 3 watch のタイムアウト

## 報告の仕方
- 進捗（completed/total と %）、現在の分類器・最新 epoch の train_loss / val_loss、最終更新からの経過時間を短く示す。
- ANOMALY の行は全部挙げ、`error_lines` と `stdout.log` の該当箇所を必要に応じて読んで、原因の候補を**推測と明記して**示す。
- `state=interrupted` / `failed` の場合、再開は「同じコマンドを再実行すると resume できる」というランチャーの仕様を案内する（実行はしない）。`--max-attempts` の上限に達している場合は、勝手に引き上げず人間の判断を求める。
- epoch 数や val_loss の良し悪しを、研究上の結論（どの条件が良いか）として語らない。比較が必要なら `training-log-analyst` subagent を使う。

## 監視と通知
- 定期監視: `/loop 30m /train-status`。
- 変化が起きるまで待つ方法（ポーリングの往復が不要）: Bash の `run_in_background: true` で
  `/usr/bin/python3 -I .claude/skills/train-status/train_status.py --watch --interval 120 --max-hours 12`
  を実行する。state が変わるか新しい異常が出たときに終了するので、終了を通知で受け取ってから報告する。
- **PushNotification を使う条件**: 監視中（/loop または watch の終了時）に、(a) 新しい ANOMALY が出た、(b) state が complete / failed / interrupted になった、のどちらかのときだけ送る。1 行・200 字以内で、先頭に要点を置く（例: `学習停止: phase4_v3 failed at 312/805 (CUDA OOM)`）。毎回の進捗報告や変化なしのときは送らない。
