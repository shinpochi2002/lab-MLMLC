# checkpoint・保存容量

## 今回の実ファイル

| 試行 | 容量byte | GPU再ロードlogits | 旧推論logits |
| --- | --- | --- | --- |
| api_cv_multi | 438,025,709 | 完全一致 | 完全一致 |
| api_holdout_multi | 438,170,285 | 完全一致 | 完全一致 |
| api_single_output | 438,013,421 | 完全一致 | 完全一致 |
| api_one_positive | 438,013,421 | 完全一致 | 完全一致 |
| category_holdout | 438,022,637 | 完全一致 | 完全一致 |
| category_cv | 438,016,493 | 完全一致 | 完全一致 |
| api_cv_multi_lr3e5 | 438,025,709 | 完全一致 | 完全一致 |
| category_cv_lr3e5 | 438,016,493 | 完全一致 | 完全一致 |
| category_cv_final | 438,016,493 | 完全一致 | 完全一致 |

新規9モデルの合計は3,942,320,661 byte（3.942 GB、3.672 GiB）。別の専用 `results/hierarchical_api_selection/phase_4_gpu_recheck_v1/retry1/` 以下へ保存した。全モデルのSHA-256・容量・パスはcheckpoint_manifest.json。初回の失敗側にはconfig/例外だけがあり、学習重みはない。

Validationありの試行はbest_model.pth、booking固定設定と最終全12件学習はmodel_weights.pthを保存。各々に固定順api_labels.jsonまたはcategory_labels.jsonを保存した。重みは裸のbert.* / classifier.* state_dictで、実GPU上の再ロード、strict load、同一入力のlogits完全一致、既存推論クラスとの完全一致を確認した。

## 既存本番runの保存仕様

既存training.runは各epochごとにディスク保存する方式ではなく、train_one内で最良重みをCPUメモリに保持し復元した後、比率×Fold×lrごとに1個保存する。本格runはすべての条件の最良checkpointを永続保持し、その後最終全開発モデルを別保存する。API固定設定55件は条件選択なしで最終モデルを保存する。optimizerやschedulerの状態は保存せず、完全な途中再開checkpointではない。

前回算出した条件選択2,600＋最終805の全保持は約1.49 TB、最終805のみでは約353 GBという規模は変わらない。今回の実checkpointは1個438,013,421〜438,170,285 byteで、その見積もりと整合した。新たに全モデル分のファイルは生成していない。

既存CLIにはfinal-only/selected-only保持引数がなく、runの戻り後には条件checkpointが既に保存されている。スモークは2番目lrのディスク保存を省くが、データ/長さも縮小する別モードなので本番の保持削減手段として使わない。既存runを完全に無変更で起動しながら保持量だけを指定する公開設定は確認できなかった。

## 最小限の変更案（今回は未実装）

将来必要なら既存runの保存分岐にopt-inの保持policy引数を加え、最終モデルだけ、または選択条件のモデルだけを永続保存する。入力/コードhash、seed、全条件のhistory・best_epoch・最良state hash・選択理由・最終モデルは維持する。研究上の選択規則、損失、最終BERT再初期化は変えない。既存既定動作は維持し、将来の新規出力だけに適用する案である。

既存モデルや過去checkpointの自動削除・整理・移動・圧縮は実装も実行もしていない。今回も9試行分を保持して監査できるようにした。
