# 代表分類器のGPU検証

**基本動作は6分類器すべてPASS。通常設定batch8・max_length512・FP32を維持し、OOM0件。** 実行は既存training.train_oneであり、新たなBERT学習ループは実装していない。代表1Fold、API比率1、Train最大16・Val最大8というGPU動作確認用の縮小範囲である。

## 代表6件の実測

| ケース | 元Train/Val | 使用Train/Val | 出力 | epoch秒（各回） | train_one秒 | 最大allocated GiB |
| --- | --- | --- | --- | --- | --- | --- |
| api_cv_multi | 14/1316 | 14/8 | 5 | 2.282, 1.113 | 7.551 | 3.850 |
| api_holdout_multi | 2772/791 | 16/8 | 52 | 1.570, 1.528 | 6.352 | 3.852 |
| api_single_output | 90/788 | 16/8 | 1 | 1.655, 1.230 | 6.659 | 3.852 |
| api_one_positive | 2/792 | 2/8 | 1 | 0.186, 0.165 | 3.759 | 2.131 |
| category_holdout | 17526/4381 | 16/8 | 4 | 1.569, 1.235 | 6.463 | 3.852 |
| category_cv | 9/3 | 9/3 | 2 | 1.027, 1.003 | 5.306 | 3.850 |

bookingのVal8は別途GPUで実行した負例のみの診断評価であり、train_oneのValは0として条件選択・Early Stoppingを行っていない。元Validation792件を8件へ縮小して読み、診断lossは有限だった。診断評価自体の時間0.567秒は上表のtrain_one秒に含めない。

| ケース | 最終Train loss | 最終Val loss | best epoch | Train正/負サービス |
| --- | --- | --- | --- | --- |
| api_cv_multi | 1.163614 | 1.016307 | 1 | 7/7 |
| api_holdout_multi | 0.873556 | 0.726180 | 2 | 15/1 |
| api_single_output | 0.693328 | 0.709595 | 1 | 7/9 |
| api_one_positive | 0.461905 | 0.604965 | 選択なし | 1/1 |
| category_holdout | 0.977116 | 0.959468 | 1 | 16/0 |
| category_cv | 0.665893 | 0.627240 | 2 | 9/0 |

全件で、ローカルBERT初期化、モデル/入力cuda:0転送、有限BCEWithLogitsLoss、encoder/classifier勾配の有限かつ非0、双方のAdamW更新、指定lrの反映、固定出力次元、Train由来pos_weight、保存・再ロード、GPU上のlogits完全一致、既存推論クラスのstrict loadとlogits完全一致を確認した。閾値は既存のSigmoid>=0.5のまま。

全クラスのTrain正/負件数と重みは各result.jsonのtraining.train_label_weightsに記録した。mappingは縮小Train16件で52出力中37出力の正例が0となり、既存safe_weightsの補正1.0が適用された。全件データの支持不足だとは解釈しない。固定出力を縮小しなかったこと、および37出力でも有限lossで実行できたことを確認しただけで、全出力を十分に学習したとは主張しない。

## 追加の選択・最終再学習接続

| 試行 | lr | 使用Train/Val | epoch | train_one秒 | 最大allocated GiB |
| --- | --- | --- | --- | --- | --- |
| api_cv_multi_lr3e5 | 3e-05 | 14/8 | 2 | 6.083 | 3.850 |
| category_cv_lr3e5 | 3e-05 | 9/3 | 2 | 5.140 | 3.850 |
| category_cv_final | 3e-05 | 12/0 | 2 | 5.146 | 3.850 |

api_cv_multiとcategory_cvでlr3e-5を追加し、lr2e-5と同一初期state hashを確認。実GPUの最良Val loss・best_epochを既存choose_configへ渡し、両ケースともこの限定データではlr3e-5・epoch2が選ばれ、JSONへ保存された。APIはratio1のみ・1Fold・縮小データの接続確認であり、本番の負例比率最適化・全CV選択結果ではない。

category_cv_finalはload_classifierのfinal_training IDs全12件を使用し、選ばれたlr3e-5・2epochで事前学習BERTから初期化し直した。Fold重みを最終学習の初期値にしていない。ESなしで学習し、最終model_weights.pthを保存、GPU再ロードと既存推論に一致した。本格全653モデルの学習ではない。

## Early Stoppingの確認範囲

Validationありのケースでは最良epochと最良state hashが記録され、既存train_one内部の復元検査に成功した。api_cv_multi、api_single_output、category_holdoutはbest epoch1・実行2epochで、後の重みから最良重みへ実際に復元してからcheckpointを保存した。mappingとcategory_cvはbest epoch2だった。

2epoch制限のためpatience3による停止発火はGPUでは未検証。既存のCPU合成テストを今回再実行し、best epoch2・停止epoch5・最良重み復元を確認した。合成モデル・Validation値のモックによる検証と実BERT GPU検証は分けて扱う。既存テスト5件はPASS、失敗/skip0。停止を発火させるための長時間BERT学習は実施していない。

## 計測値の範囲

train_one秒は関数呼出し直前から復元を含む返却までで、初期ロード・tokenize・初期hash・実学習・Validation・best重みコピー/復元を含む。checkpointのディスク書込・再ロード・旧推論照合は含まない。epoch秒は最初のTrain forward直前から既存epoch JSON出力までで、Train・Val・best stateコピー/hashを含む観測値。初回入力転送・DataLoader先頭取出しは開始前で、純粋なGPU kernel時間でもない。同期と観測hookの負荷も含む。

allocated最大は3.852 GiB、reserved最大は4.035 GiB。いずれもtrain_one区間のプロセス内ピークで、checkpoint再ロードを含むプログラム全体・他プロセス・GB10全体のメモリピークではない。

ここで得た少数サンプルの秒数・メモリを全件や全3,405回へ外挿していない。実データ全件での完走・全Foldの動作・長期収束・推薦性能は未検証。固定Validation100/Test236、階層推薦評価は一切使用していない。

## 計測補助のエラーと復旧

初回6呼出しは今回作成したEpochStreamにisattyがなく、tokenizer初期化中に停止した。GPU学習epochは0。既存実装のエラーではない。初回補助コード・config・例外ログは保持し、今回の補助だけに端末メソッドを加え、別retry1出力で再実行した。

再実行は9呼出し・合計18epochすべてPASS。初回6と合わせて15呼出しで、事前の最大18呼出し以内。OOM再試行やbatch変更は不要だった。再実行ログには、Transformersのloggerが観測用の閉じたstreamを参照したLogging errorが18回残った。これは後続のロード警告の表示先による補助処理由来で、BERT処理・state復元・logits一致はすべて成功している。失敗を隠さず記録し、ログを整えるためだけの追加BERT学習は行っていない。
