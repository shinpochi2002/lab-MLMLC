@AGENTS.md

## Claude Code 固有の補足
- AGENTS.md の「Codex」は Claude Code にも読み替えて適用する。
- 研究資産（data/ models/ results/ analysis/ archive/）は `.claude/settings.json` の deny と `.claude/hooks/guard_bash.py` で保護している。ガードに止められた場合は回避策を探さず、人間に対象と操作を示して判断を仰ぐ。
- 検証は `/fast-verify`、最終報告は `/change-report` を使う。
- 独立レビューは `independent-reviewer` subagent で行えるが、同一セッション内のため「準独立レビュー」と記録し、別セッションのレビューを実施済みとは扱わない。
