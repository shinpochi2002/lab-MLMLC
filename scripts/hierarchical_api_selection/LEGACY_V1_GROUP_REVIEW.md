# v1学習設定・group分割実験の独立レビュー

実施日：2026-11-19（日本時間）。対象HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d`、`main`。

学習担当と評価担当の2つの別agentが読み取り専用で独立レビューを実施した。
初回レビュー中は対象をhashで固定し、親agentもコードを変更しなかった。
初回のP2所見5件を親agentの実装工程で修正し、関連テストを追加した。
修正後の独立再レビューで5件すべての解消を確認した。追加の重大所見はない。
コード/CPU検証の範囲でレビュー工程を完了し、GPU実行・実モデル性能は未検証として分離する。

## 対象

- 学習：`run_legacy_v1_on_v2_data.py`、`tests/test_legacy_v1_on_v2_data.py`、学習仕様書。
- 評価：`../inference/run_legacy_v1_group_hierarchy_evaluation.py`、対応テスト、評価仕様書。
- 既存推論3ファイルの未コミット差分は別作業として保護し、今回の変更対象から除外した。
- 既存データ、モデル、結果、学習・評価の本番出力は変更していない。本番出力はまだ存在しない。
- 68分類器の全出力0重み、固定Test236が過去参照済み336件からの事後分割である点は、既知限界として確認し、今回のバグ件数から除いた。

## 初回の独立レビュー所見と修正

| ID | 重大度 | 再現した問題 | 修正 |
|---|---|---|---|
| T1 | P2 | 共通本文だけ変更しても、個別splitのhashが同じなら新計画が受理された | lookup前にP3の正式source_manifestの本文hashと照合。source_manifest自体も実験の入力hashに含める |
| T2 | P2 | 稼働中にPython/依存環境が変わっても後続workerがfitへ到達できた | 各workerで実Python・実行ファイル・依存version・CUDA・cache資産をfingerprint内runtimeと照合する |
| E1 | P2 | 別の100/236所属で作ったmanifest/subsetを--split-dirへ渡すと評価・選定できた | 承認済みdefault manifestとのbyte hash一致を必須化。同一コピーは許可 |
| E2 | P2 | fingerprint外のenvironment.cache_path/hashだけを別vocabへ差し替えられた | 実際に使うcacheをidentity.runtimeへ結び付け、外側metadataとの一致を確認する |
| E3 | P2 | metadataが正しいcacheなら、出力外ラベルや確率と矛盾する予測を受理した | 新評価器専用Predictorでsample keys・payload coverage・確率形状/有限性/範囲・0.5閾値によるラベル集合を検証する |

T1は現在の本文データが壊れているとの指摘ではなく、変更済み本文を正式入力として受理する検証欠落。
E3は既存評価器から継承した問題。既存評価器を編集せず、新評価器のprivate subclassで対応した。
分割、教師、閾値、指標、学習率、損失、Early Stoppingなどの実験方針は今回の修正で変更していない。

## 対象hash

| 対象 | 初回対象SHA-256 | 修正後SHA-256 |
|---|---|---|
| 学習コード | e4be5fe3fe6ec4933828699f49cc89cfb076814ff553b2a6052887c58bd31b46 | 96014cd4522a0a422ddb9029eba2d281e3f0880722a6188e5be05c3c79bcd397 |
| 学習テスト | a1de46c4126d90cb2c6b31f2e81ec968ebb47f3ec38ac898dee415a3391a50e5 | 924a25459729cd6728dcef00b5517847cc88fc669c199ae5311df3e55a537478 |
| 評価コード | 26aa91b3a892d73871ff45b21ea9c2dbc88c8e5e062a498021cb39663c321eb3 | 375b0b0f01d62e4f1a26ebfa6a805270ad96bc807a28c580cc36ed12fa11f5f3 |
| 評価テスト | bdaf67598e9e59efc400e13d04783deb8f106ffdd03814b289da1c92e8f28f66 | b6f3b7f8f5654af57182ba7eba9b77143db82a6c026beb3b54bf5cdafc0136f5 |

修正後仕様書：学習`cb7c1b06d67b8d1415d10e809d3f6367ab3da26dcda720621965a538b364bd6e`、評価`110415ce0d0e299ef4b99d2394a4c878de743ca51fe06a66384acf06207c6b51`。

## 検証

親agentの修正後確認：

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B -m unittest discover -s scripts/hierarchical_api_selection/tests -p 'test_legacy_v1*.py' -v
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/hierarchical_api_selection/run_legacy_v1_on_v2_data.py --dry-run --device cuda:0
```

- 最終CPUテスト：学習11件＋評価8件＝19件PASS、終了コード0。
- 追加テストの初回実行ではテスト内の変数配置ミス1件でFAIL。配置を修正して全19件を再実行しPASSした。学習・評価条件の変更ではない。
- 正常な本文・環境でのdry-run：805分類器・1,159 fits・全933分割でgroup重複0、終了コード0。
- 最終重み見積352,609,449,128 bytes、容量要求409,345,230,521 bytes。新しい本番出力を作成していない。
- 構文・空白・git diff --check：PASS。
- 学習完了モデルによるregistry実接続、GPUの学習・推論、全件完走、推薦性能：未実施。

## 再レビュー結果

- 学習担当：T1/T2の解消を確認。本文変更の初回再現は正式hash不一致で拒否された。
  実runtimeの6項目と、外側metadataの6項目それぞれの差異が拒否され、fit未到達・artifact未作成を確認。
  修正後の対象19件を独立再実行し全件PASS、終了コード0。追加の重大所見なし。
- 評価担当：E1/E2/E3の解消を確認。所属を1件交換した固定分割はCLI終了コード1で拒否し、出力未作成。
  cache path/hashの差し替えを拒否し、不整合な確率/予測cacheも拒否した。正常cacheはモデルをロードせず利用できる。
  評価側8件を独立再実行し全件PASS、終了コード0。追加の重大所見なし。
- 両担当とも指定した修正後hashの不変を確認。GPU学習・実モデル評価・既存成果物変更は行っていない。

独立レビューはコードとCPUで確認できる条件を対象とする。GPU実行承認、研究上の性能保証、人間の理解度確認が完了したことを意味しない。

## 2026-11-26の追加差分

稼働中の追加監査で判明した「評価再開identityに実際の数値環境が含まれない」点を、評価準備の範囲で修正した。
Python・各ライブラリ・CUDA・driver/GPU識別情報・数値設定をidentityへ記録し、再開時とValidation→Testで一致を要求する。
CPUの限定テスト9件PASS、終了コード0。評価CLIやGPU推論を呼ぶ試験は今回実行していない。
この追加差分の独立レビューは未実施。上記の旧hashを対象にした再レビュー結果を、新差分のレビュー済みとは扱わない。
