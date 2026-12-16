@AGENTS.md

## Claude Code 固有の補足
- AGENTS.md の「Codex」は Claude Code にも読み替えて適用する。
- 研究資産（data/ models/ results/ analysis/ archive/）は `.claude/settings.json` の deny と `.claude/hooks/guard_bash.py` で保護している。ガードに止められた場合は回避策を探さず、人間に対象と操作を示して判断を仰ぐ。ガードは文字列ベースの補助で、Python スクリプト内の書き込みは検出できない。隔離なしの unittest/pytest 実行は確認を求める（results/ に書き込むテストがあるため。通常は `/fast-verify` を使う）。これもコマンド文字列による補助判定で、`make test`、`python -m coverage run -m pytest`、`$PY -m pytest`、`-c` 内のコードからの実行などの間接実行は検出しない。保護ディレクトリの Edit deny は起動ディレクトリ基準（`/data/**`）と絶対パス（`//home/nakagawa/lab-MLMLC/data/**`）の両方を置いている。リポジトリを移動したら絶対パス側を更新する。ガード（`guard_bash.py`・トークン節約用の `guard_read.py`）を変更したら `python3 -I -m unittest discover -s .claude/hooks -p 'test_guard_*.py'` を実行する（`tests/` には置かない。`/fast-verify` の期待件数が変わるため）。
- Claude Code はこのディレクトリ（lab-MLMLC）をワークスペースとして起動する。ホームで起動すると上記の設定・フック・スキルが読み込まれない。
- 検証は `/fast-verify`、最終報告は `/change-report` を使う。
- BERT 学習: 本番実行（`--run`）は人間が tmux で起動する。Claude は `/train-prep` で dry-run とディスク・GPU の確認をし、起動コマンドを提示するまで。監視は `/train-status`（`/loop 30m /train-status` または `--watch`）、結果の集計・比較は `training-log-analyst` subagent を使う。
- 学習の監視中に新しい異常か終了（complete / failed / interrupted）を検出したときだけ、PushNotification で知らせる。
- 独立レビューは `independent-reviewer` subagent で行えるが、同一セッション内のため「準独立レビュー」と記録し、別セッションのレビューを実施済みとは扱わない。

## トークン節約（Claude Code 運用ルール）
- 大きいファイル（200KB 超）は全文を読まない。`.claude/hooks/guard_read.py` が limit なしの Read を拒否する。`jq`・`python3 -I -c`・`head -c`・`grep -m` でキー・件数・該当行だけ取り出す。
- 検証・監視は要約を出力するスクリプトを優先する: `/fast-verify` は `summary.md` だけ読み、`report.json` は必要なキーだけ抽出する。学習状況は `/train-status`（`train_status.py`）の要約を使い、`stdout.log` を全文読まない（`tail -n 50` か `grep`）。
- 長時間の監視はスクリプト側の `--watch`／Monitor で異常時だけ起こし、短い間隔の `/loop` で何度も確認しない（目安 30m 以上）。
- subagent は独立レビューや大量の検索など、文脈を分ける意味がある作業だけに使う。小さな確認は本体で行う。
- コマンド出力は必要な範囲に絞る（`| tail`、`| head`、`grep -c`、`--quiet`）。全件ログを貼らない。
- 話題が変わったら `/clear`、長くなったら `/compact` を人間に提案する。
