@AGENTS.md

## Claude Code 固有の補足
- AGENTS.md の「Codex」は Claude Code にも読み替えて適用する。
- 研究資産（data/ models/ results/ analysis/ archive/）は `.claude/settings.json` の deny と `.claude/hooks/guard_bash.py` で保護している。ガードに止められた場合は回避策を探さず、人間に対象と操作を示して判断を仰ぐ。ガードは文字列ベースの補助で、Python スクリプト内の書き込みは検出できない。ガードを変更したら `python3 -I -m unittest discover -s .claude/hooks -p 'test_guard_bash.py'` を実行する（`tests/` には置かない。`/fast-verify` の期待件数が変わるため）。
- Claude Code はこのディレクトリ（lab-MLMLC）をワークスペースとして起動する。ホームで起動すると上記の設定・フック・スキルが読み込まれない。
- 検証は `/fast-verify`、最終報告は `/change-report` を使う。
- BERT 学習: 本番実行（`--run`）は人間が tmux で起動する。Claude は `/train-prep` で dry-run とディスク・GPU の確認をし、起動コマンドを提示するまで。監視は `/train-status`（`/loop 30m /train-status` または `--watch`）、結果の集計・比較は `training-log-analyst` subagent を使う。
- 学習の監視中に新しい異常か終了（complete / failed / interrupted）を検出したときだけ、PushNotification で知らせる。
- 独立レビューは `independent-reviewer` subagent で行えるが、同一セッション内のため「準独立レビュー」と記録し、別セッションのレビューを実施済みとは扱わない。
