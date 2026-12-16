# Phase 4 GPU復旧後の事前検証 実行報告

実施日：2026-10-22 JST。総合判定：**WARNING**。既存学習コードによる代表6分類器の実BERT GPU基本動作はすべて成功した。本格学習は開始していない。

GB10に対するPyTorchのcompute capability警告、全件/他Fold/長時間実行が未確認であること、checkpoint保持量の判断が残るため、無条件のPASSとはしない。既存実装を全面改修する必要は検出されなかった。現環境で小規模GPU学習を実行できることは確認できており、今回の確認範囲でFAILとなる本番コードの不具合は検出していない。

## 1. GPUと代表分類器

NVIDIA GB10 1枚、driver580.178.04、PyTorch2.10.0+cu128、CUDA runtime12.8。小テンソルから実BERTまでGPU上でforward/backward/optimizer更新を確認。詳細は[gpu_environment_report.md](gpu_environment_report.md)。

| ケース | 元Train/Val | 使用Train/Val | 出力 | epoch秒（各回） | train_one秒 | 最大allocated GiB |
| --- | --- | --- | --- | --- | --- | --- |
| api_cv_multi | 14/1316 | 14/8 | 5 | 2.282, 1.113 | 7.551 | 3.850 |
| api_holdout_multi | 2772/791 | 16/8 | 52 | 1.570, 1.528 | 6.352 | 3.852 |
| api_single_output | 90/788 | 16/8 | 1 | 1.655, 1.230 | 6.659 | 3.852 |
| api_one_positive | 2/792 | 2/8 | 1 | 0.186, 0.165 | 3.759 | 2.131 |
| category_holdout | 17526/4381 | 16/8 | 4 | 1.569, 1.235 | 6.463 | 3.852 |
| category_cv | 9/3 | 9/3 | 2 | 1.027, 1.003 | 5.306 | 3.850 |

batch8、max_length512、FP32、seed42、API比率1、1Fold・最大2epoch。元件数と縮小使用件数を区別した。bookingのValは診断用途のみ。全9試行の詳細は[gpu_training_results.csv](gpu_training_results.csv)、各loss・ESとメモリの測定範囲は[gpu_validation_report.md](gpu_validation_report.md)。

## 2. 既存実装を維持して実行した範囲

既存training.verify_inputs、load_classifier、bounded_subset、train_one、safe_weights、choose_config、encode、evaluate、model_class、legacy_inference_classを再利用した。BERT学習ループ・損失・optimizer設定・seed・固定出力順・既存分割・推論コードの変更は0件。検証では外側の観測hookで時刻、forward形状、勾配、更新を記録し、元メソッドへ引数をそのまま渡した。hookは試行後に解除した。

追加したのは本新規報告ディレクトリ内のGPU検証補助・集計スクリプト・ログ・config・CSV/Markdownと、専用resultsディレクトリ内の9モデル・label JSON・resultである。既存Phase1〜3、前回Phase4、既存学習/推論コードは保持した。初回補助のisatty欠落を直したことと、本番コードを変更したことを混同しない。

予定は9 train_one呼出し・各最大2epoch、OOM時のbatch4限定再試行を含め最大18呼出し/36epochと事前記録した。初回補助によるBERT前失敗6件を含め実際は15呼出し、実BERT学習はretry1の9件・18epoch。各試行前に条件を保存し、50epochや全分類器へ進むコードは呼ばなかった。

## 3. 最良epoch・保存復元・推論

5種類の主ケースでValidation Lossとbest epochを記録し、最良重み復元に成功。うち3ケースで2epoch目より1epoch目が最良となり、以前の重みへ実GPUで復元した。bookingは既存fixed_configなので開発評価による選択なし。

9モデルすべてのGPU再ロードlogitsと既存推論クラスのlogitsが同一入力で完全一致し、固定ラベル順も一致した。patience3の停止発火はGPU2epochでは未検証、既存のCPU合成停止テストは今回再実行してPASS。この違いを報告に記載した。

## 4. 負例比率・lr・epoch・最終再学習接続

API152分類器について生成済み1/3/5比率ファイルを全件読み、Validation ID一致、Train正例集合一致、正負件数を確認した。全1,260行の比率×Fold/final記録は[negative_ratio_connection.csv](retry1/negative_ratio_connection.csv)。条件に応じてTrain集合・件数が切り替わる。データ再生成・再サンプリングは行っていない。

不足の全件は以下。mappingはratio3と5で同じ負例上限に達し、socialのratio5も不足する。新しいエラーではなく保存データの上限であり、実比率を添えて解釈する必要がある。

| UID | 比率 | 用途 | 正例 | 負例 | 実比率 |
| --- | --- | --- | --- | --- | --- |
| api_classification/category_mapping | 3 | fold_01 | 1386 | 1821 | 1:1.3139 |
| api_classification/category_mapping | 3 | final_refit | 1720 | 2278 | 1:1.3244 |
| api_classification/category_mapping | 5 | fold_01 | 1386 | 1821 | 1:1.3139 |
| api_classification/category_mapping | 5 | final_refit | 1720 | 2278 | 1:1.3244 |
| api_classification/category_social | 5 | fold_01 | 584 | 2621 | 1:4.4880 |
| api_classification/category_social | 5 | final_refit | 718 | 3276 | 1:4.5627 |

API CVとカテゴリCVで実際のlr2e-5/3e-5のloss・best_epochを既存choose_configへ渡し、限定試行の選択結果を保存した。2lrで初期重みhashは一致。選択lrは両ケース3e-5・epoch2だったが、1Fold/縮小データの実行接続確認であり本番の最適条件ではない。API比率選択は今回はratio1だけの候補に限定し、比率3/5との性能比較は行っていない。既存の選択規則の合成テストもPASS。

カテゴリCVの全開発12件を、選択lr/epochと新規BERT初期化で最終再学習し、保存・再ロードまで実行した。APIのfinal_trainingは既存loaderで全3比率とも参照・正負件数を確認した。残る97選択対象は3比率×2lr×全Fold、55固定設定はratio1/lr2e-5/epoch10という本番経路を変更していない。

## 5. 実測と容量

主6件のtrain_one呼出しは3.759〜7.551秒。epoch観測は0.165〜2.282秒で、縮小データの値である。PyTorch allocatedピークは最大3.852 GiB、reservedピークは最大4.035 GiB。全件・全3,405回の時間や容量へ外挿していない。

checkpointは9個、約3.942 GB。今回の実ファイルと既存本番保持仕様・変更案は[checkpoint_report.md](checkpoint_report.md)。全条件の最良モデルを保持する現コードは、最終805モデル約353 GBに加えて条件選択分も保存し総約1.49 TBとなる。削除処理や新しい自動整理機能は追加していない。

## 6. エラー・警告・限界

| 項目 | 判定・対応 |
| --- | --- |
| GPU復旧・小テンソル | PASS |
| 6代表の実BERTと追加3試行 | PASS、OOM0 |
| 本番コードの実行エラー | 今回は検出なし |
| 初回6件のisattyエラー | 今回の観測補助が原因。初回ログ保持、本番コード無変更で別retry1へ再実行 |
| 後続ロードのLogging error18件 | 観測用の閉じたstreamをloggerが保持した補助処理の警告。演算・保存復元・logits比較は成功 |
| BERTロードのcls.* unexpectedキー | 元キャッシュの事前学習用headとBertModelの差。分類器stateのstrict load不一致ではない |
| GB10 compute capability12.1警告 | torchビルド対応範囲の警告は残る。今回通った演算以外の完全互換性は未保証。環境自動変更なし |
| mapping縮小Trainの37出力正例0 | 少数抽出に伴うもの。既存safe_weights補正で有限loss、全件教師監査の不良と混同しない |
| GPUでpatience3停止 | 未検証。2epoch制限を維持、既存合成テストで別途確認 |
| 全件/全Fold/長時間/推薦性能 | 未検証。固定100/236での評価は実施せず |

## 7. 資産保護・再現性・レビュー

開始HEAD `5002c91ba16d19d725c0b684fdc38a4cc37f513d`、作業ツリー差分・未追跡・ignoreをlogsへ記録。終了時の既存15,475ファイルmetadata変更0、既存入力/コード1,182hash一致。既存モデル全体のビット単位hash照合ではないが、既存モデルを上書き・削除する操作は行っていない。生成モデル9件は全内容hashを確認。

各試行の全entity IDs・本文参照元・label順・code/cache hashは[execution_plan.json](retry1/configs/execution_plan.json)と専用resultsのconfig.json/result.json。実ログ・epoch実測はretry1/logsおよび各result.json。初回失敗コードはgpu_recheck_initial.py、修正版はgpu_recheck.pyで保持した。再実行すると既存出力との衝突で停止するため、再検証は必ず新規出力先を用いる。

別セッションでの独立レビューは未実施。自己点検を独立レビュー完了と呼ばない。AGENTS.mdの理解度確認に対し、ユーザーから「少数サンプルでできているなら基本的に全件もうまく行くと考えたい」と回答を受け、基本動作の有力な根拠にはなる一方、全件の完走・収束・性能の保証とは区別する必要を説明した。全本格学習の開始承認とは解釈していない。

## 8. 本格学習へ進めるか

**GPU基本動作と既存コードの再利用可能性は確認できた。総合WARNINGとして、本格学習前にGB10/PyTorch警告とcheckpoint保持方針を確認・判断することを推奨する。** 小規模試行に成功したため、GPU利用不能だった前回のFAIL理由は解消した。既存コードの全面書換えやデータ再生成は不要。

本検証は推薦性能・収束・全分類器の長時間学習成功を保証しない。本格学習は開始せず、今回の報告で作業を終了する。全152 API・653カテゴリの本格学習、全16階層の評価、固定Validation100/Test236による性能評価・選択、パレート作成、階層再構築は実施していない。
