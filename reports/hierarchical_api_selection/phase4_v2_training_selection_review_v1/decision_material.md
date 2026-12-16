# Phase 4 v2 カテゴリ分類器：epoch選択・判定閾値の判断資料

作成日：2026-11-17  
対象HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d` (`main`)  
対象実装：Phase 4 fast v2 のカテゴリ分類器653個・661分割  
資料の目的：学習済みモデルの性能低下について、学習失敗・epoch選択・判定閾値を区別し、今後の研究方針を人間が判断できる材料を整理する。  

## 0. Chatへ貼るための要約

Phase 4 v2のカテゴリ分類器は、学習処理、checkpoint保存・復元、ラベル順、推論互換性の面では正常に完了している。一方、モデル選択の目的関数に不整合がある。

- 学習にはTrain由来の`pos_weight`を使ったWeighted BCEを使用する。
- best epochとEarly Stoppingは、Weighted Validation Lossの最小値だけで決める。
- 実際の分類性能は、sigmoid確率を一律0.5で二値化したF1で評価する。
- 階層推薦では、第一層の偽陰性は正解経路を閉じ、偽陽性は不要な下位経路を増やす。

カテゴリ661分割中559分割で、Loss最小epochとmicro-F1最大epochが一致しなかった。第一層は16構成すべてで不一致だった。

選定階層`layer3_12_4_3`の第一層では、現在はLoss最小のepoch 2が選ばれているが、0.5閾値のmicro-F1はepoch 5まで改善していた。

| epoch | Validation Loss | micro-F1 | Precision | Recall |
|---:|---:|---:|---:|---:|
| 2 | **0.6615** | 0.5220 | 0.3816 | **0.8258** |
| 5 | 0.9347 | **0.6209** | **0.5283** | 0.7528 |

ただし、epoch 2 checkpoint自体にも識別能力はある。元の内部Holdout 4,383件で閾値だけを変えると、micro-F1は0.5閾値の0.5220から0.85閾値の0.6500へ上昇した。したがって、問題を「epoch 2が悪い」だけで説明することはできず、未校正の確率に一律0.5を使うことも主要因である。

最終判断として、次のどれを正式方針にするか決める必要がある。

1. 現行を維持し、結果を研究上の限界として報告する。
2. best epochをLoss最小からmicro-F1最大へ変更する。
3. epochと分類器単位の共通閾値を内部開発データで同時選択する。
4. 第一層だけはRecall制約付きのF1で選び、下位層と異なる選択規則を採用する。

推奨する検証順は、全653分類器を再学習する前に、12出力・51出力・4出力の第一層3個だけを新規出力先で比較することである。固定Test236件は条件選択に使わない。

## 1. 今回確認した範囲

### 読み取り確認

- カテゴリ分類器653個の`training_results.json`
- 661分割のepoch履歴、best epoch、最終再学習epoch
- Train由来`pos_weight`
- 16階層構成の第一層モデルと固定Validation予測キャッシュ
- 選定階層`layer3_12_4_3`の内部Holdout分割
- 評価コードの閾値処理
- checkpointの保存・復元記録

### 今回実行した追加診断

- 保存済み第一層epoch 2 checkpointを、元の内部Holdout 4,383件へ再推論
- 保存済みepoch 2 checkpointと全データ再学習済み最終モデルを、固定Validation100件で比較
- いずれも推論のみ。追加学習、モデル保存、データ更新、Test236件の再評価は実施していない。

## 2. 現行処理のデータフロー

```text
Train
  └─ Train内の正例数・負例数からpos_weightを計算
       └─ Weighted BCEWithLogitsLossで学習

内部Validation
  ├─ Weighted Validation Lossを計算
  ├─ sigmoid >= 0.5でPrecision/Recall/micro-F1を計算
  └─ Weighted Validation Loss最小epochをbest epochとして保存

最終再学習
  ├─ best epoch数だけを採用
  ├─ BERT初期値から全開発データで再学習
  └─ 最終モデルを保存

固定Validation100件
  └─ 16階層構成の選定

固定Test236件
  └─ 選定済み1階層構成の最終評価
```

重要点は、学習Loss、epoch選択、二値判定、最終推薦評価が同一の目的関数ではないことである。

## 3. 実装上確認できた事実

### 3.1 正常に動作している部分

| 確認項目 | 結果 |
|---|---|
| カテゴリ分類器学習結果 | 653/653存在 |
| 条件選択分割 | 661/661存在 |
| 非有限Train/Validation Loss | 検出なし |
| best checkpoint復元失敗 | 0件 |
| 保存・再読込後の予測不一致 | 0件 |
| 旧推論クラスとのlogit不一致 | 0件 |
| 出力ラベル順・モデル出力次元の不一致 | 検出なし |
| 最終モデルと既存固定Validation確率キャッシュ | 最大絶対差0.0 |

このため、「学習プロセスが途中で壊れた」「異なるモデルを読んだ」「ラベル順を間違えた」という説明を支持する証拠はない。

### 3.2 現行の選択基準

- `BCEWithLogitsLoss(pos_weight=Train由来重み)`を使用する。
- 各epochのValidationでは、同じWeighted Lossを計算する。
- best epochはValidation Loss最小で決める。
- micro-F1は記録されるが、カテゴリ分類器のbest epoch選択では主基準ではない。
- 推論閾値は全分類器・全ラベル共通で0.5固定である。

根拠コード：

- `scripts/hierarchical_api_selection/api_negative_sampling/training.py:103-106`
- `scripts/hierarchical_api_selection/api_negative_sampling/training.py:116-126`
- `scripts/hierarchical_api_selection/api_negative_sampling/training.py:143-166`
- `scripts/hierarchical_api_selection/api_negative_sampling/training.py:17-45`
- `scripts/inference/run_phase4_v2_hierarchy_evaluation.py:30`
- `scripts/inference/run_phase4_v2_hierarchy_evaluation.py:275-296`

## 4. 653分類器・661分割の横断結果

### 4.1 Loss最小epochとmicro-F1最大epoch

| 層 | 分割数 | epoch不一致 | 不一致率 |
|---|---:|---:|---:|
| 第1層 | 16 | 16 | 100.0% |
| 第2層 | 241 | 213 | 88.4% |
| 第3層 | 308 | 249 | 80.8% |
| 第4層 | 96 | 81 | 84.4% |
| 合計 | 661 | 559 | 84.6% |

micro-F1最大値とLoss選択epochのmicro-F1との差は次のとおり。

| 条件 | 分割数 |
|---|---:|
| 差が0.02超 | 176 |
| 差が0.05超 | 83 |
| 差が0.10超 | 33 |
| 全分割平均差 | 0.0227 |
| 全分割中央値差 | 0.0047 |
| 最大差 | 0.8899 |

不一致だけで直ちに異常とはいえない。Lossは確率全体、F1は閾値後の二値結果を見るため、一般に最適epochが異なることはある。しかし84.6%で不一致し、研究の最終指標がF1であることから、Lossだけを主基準にする妥当性は再検討が必要である。

### 4.2 `pos_weight < 1`の影響

- 661分割中465分割で、少なくとも1出力の`pos_weight`が1未満。
- 対象分類器は457個。
- 最小値は0.00868。

代表例：

`category_classification/layer3_16_4_3/layer_03_parent_3_3`

| ラベル | Train正例 | Train負例 | pos_weight |
|---|---:|---:|---:|
| social | 922 | 8 | 0.00868 |
| support | 8 | 922 | 115.25 |

| epoch | Validation Loss | micro-F1 |
|---:|---:|---:|
| 1 | 0.5752 | 0.9590 |
| 2 | **0.2596** | **0.1037** |
| 3 | 0.6425 | 0.9828 |
| 4 | 0.8978 | **0.9936** |
| 5 | 0.9284 | 0.9936 |

現行ではepoch 2を選ぶ。`pos_weight < 1`自体はPyTorch上の不正値ではなく、正負のLoss寄与を均衡させる標準的な計算になり得る。ただし、このWeighted Lossの大小と無加重F1の大小は一致しない。この例は、Loss選択と研究評価指標が別目的であることを明確に示す。

## 5. 選定階層の第一層に関する詳細

対象：`category_classification/layer3_12_4_3/layer_01_parent_root`

| 項目 | 値 |
|---|---:|
| 出力数 | 12 |
| 全教師数 | 21,907 |
| 内部Train | 17,524 |
| 内部Validation | 4,383 |
| 分割方式 | group Holdout |
| 学習率 | 2e-5 |
| 現行判定閾値 | 0.5 |
| 選択epoch | 2 |
| 最終再学習 | 全21,907件、2epoch、BERT初期値から |

### 5.1 保存済みepoch履歴

| epoch | Val Loss | micro-F1 | Precision | Recall |
|---:|---:|---:|---:|---:|
| 1 | 0.7225 | 0.5105 | 0.3787 | 0.7827 |
| 2 | **0.6615** | 0.5220 | 0.3816 | **0.8258** |
| 3 | 0.7008 | 0.5844 | 0.4614 | 0.7968 |
| 4 | 0.8213 | 0.6133 | 0.5115 | 0.7656 |
| 5 | 0.9347 | **0.6209** | **0.5283** | 0.7528 |

確認できる解釈：

- epoch 2以降、Lossは悪化する。
- 一方でPrecisionとmicro-F1はepoch 5まで改善する。
- Recallはepoch 2が最高。
- 階層第一層ではRecall低下が正解経路喪失につながるため、micro-F1最大だけでepoch 5を採用すべきとはまだ断定できない。

### 5.2 内部Holdout 4,383件での閾値感度

保存済みepoch 2 checkpointを使用した実測。追加学習なし。

| 閾値 | Precision | Recall | micro-F1 | sample-wise F1 | 予測ラベル数/件 |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.3816 | 0.8258 | 0.5220 | 0.6002 | 2.31 |
| 0.60 | 0.4506 | 0.7823 | 0.5719 | 0.6335 | 1.86 |
| 0.65 | 0.4889 | 0.7605 | 0.5952 | 0.6448 | 1.66 |
| 0.70 | 0.5297 | 0.7351 | 0.6157 | 0.6513 | 1.48 |
| 0.75 | 0.5711 | 0.7097 | 0.6329 | **0.6541** | 1.33 |
| 0.80 | 0.6178 | 0.6751 | 0.6452 | 0.6450 | 1.17 |
| 0.85 | 0.6695 | 0.6316 | **0.6500** | 0.6236 | 1.01 |

この結果は、epoch 2が無能力なのではなく、0.5閾値ではRecall偏重・Precision不足になっていることを示す。

### 5.3 固定Validation100件での確認

固定Validationは新しい学習条件を直接決定するためではなく、16階層構成の選択に使用する。以下は原因分析用の診断値である。

最終モデルの閾値感度：

| 閾値 | micro-F1 | sample-wise F1 | 予測ラベル数/件 |
|---:|---:|---:|---:|
| 0.50 | 0.5459 | 0.6134 | 2.43 |
| 0.60 | 0.5954 | 0.6489 | 1.86 |
| 0.65 | 0.6092 | **0.6592** | 1.65 |
| 0.75 | 0.6237 | 0.6560 | 1.35 |
| 0.80 | **0.6241** | 0.6473 | 1.22 |

内部Holdoutと固定Validationの両方で、0.5より高い閾値でF1が改善する傾向は一致した。ただし、正式な閾値は内部開発データだけで決める必要がある。

### 5.4 最終再学習が原因か

固定Validation100件、閾値0.5で比較した。

| モデル | micro-F1 | sample-wise F1 | 予測ラベル数/件 |
|---|---:|---:|---:|
| 内部Trainで学習したepoch 2 checkpoint | 0.4933 | 0.5481 | 3.59 |
| 全21,907件で再学習した最終epoch 2モデル | **0.5459** | **0.6134** | 2.43 |

全データ再学習後の方が良いため、「最終再学習でモデルが壊れた」という仮説は支持されない。ただし、これは固定Validation100件における1分類器の診断であり、全分類器に一般化できる保証ではない。

## 6. 旧v1との比較で注意すべき点

旧データと固定評価文に正規化本文の重複が存在する。

| 固定評価集合 | 旧全データとの重複 | 旧studyデータとの重複 |
|---|---:|---:|
| Validation100 | 42 | 35 |
| Test236 | 86 | 71 |

旧モデルの正確な実行manifestと使用JSONが残っていないため、旧モデルが重複文を実際に学習したことは確定できない。しかし、旧`study_data`と重複するTest71件で旧第一層性能が極端に高いことから、旧v1のTest性能を完全に独立なbaselineとして扱うのは危険である。

したがって、v2改善方針を「旧v1のTest値へ戻す」ことだけで決めてはいけない。内部開発データで選択し、固定Testの再利用回数も明示する必要がある。

## 7. 問題の分類

### 確認済み

1. Weighted Validation Loss最小epochとF1最大epochが広範に不一致。
2. 第一層16個すべてで不一致。
3. 0.5固定閾値が選定階層第一層で過剰予測を起こす。
4. 内部Holdoutでも固定Validationでも、0.5より高い閾値でF1が改善する。
5. 最終再学習後のモデル保存・読込・推論キャッシュは整合する。

### 強く示唆されるが未確定

1. v2の第一層低下の主要因は、epoch選択と閾値未調整の組合せである。
2. 分岐数が多い第一層ほど、一律0.5による偽陽性経路増加の影響が大きい。
3. カテゴリ分類器の選択指標をF1側へ寄せることで推薦性能が改善する可能性がある。

### 未確認

1. epoch 3～5の重みを使った下流API推薦F1。該当epochのcheckpointは保存されていない。
2. epochと閾値を変更した場合の16階層全体の順位。
3. 第一層Recall低下と、API推薦F1のトレードオフ。
4. ラベル別閾値が分類器共通閾値より有効か。
5. 変更後にTest236件でどの程度改善するか。Testを条件選択に使ってはならない。

## 8. 方針候補

### 方針A：現行維持

内容：Weighted Validation Loss最小epoch、閾値0.5を維持する。

利点：

- 既存のPhase 4 v2結果を変更しない。
- 再学習が不要。
- Loss基準という一貫した確率学習の説明が可能。

欠点：

- 研究の主要評価であるF1と選択基準が不一致。
- 第一層の過剰予測が確認済み。
- 極端例ではF1 0.1037のepochを選ぶ。

採用可能な条件：性能改善より、現行実験の再現と限界報告を優先する場合。

### 方針B：micro-F1最大epochへ変更

内容：学習LossはWeighted BCEのまま、best checkpointとEarly Stoppingを内部Validation micro-F1基準にする。Lossは同点判定と監視に残す。

候補の優先順：

```text
micro-F1 最大
→ Recall 最大
→ Precision 最大
→ Validation Loss 最小
→ 早いepoch
```

利点：

- 現行コードへの変更が比較的小さい。
- 既存の記録指標を利用できる。
- LossとF1の大きな乖離を避けられる。

欠点：

- 0.5固定閾値問題が残る。
- 第一層でRecallが下がり、正解経路を閉じる可能性がある。
- micro-F1は頻出ラベルの影響が大きい。

### 方針C：epochと分類器共通閾値を同時選択

内容：各epochで、内部Validation上の事前固定した閾値グリッドを評価し、epochと閾値の組を選ぶ。

例：

```text
threshold = 0.30, 0.35, ..., 0.90
primary = sample-wise F1 または micro-F1
tie-break = Recall, Precision, Loss, earlier epoch
```

利点：

- 今回確認された主要な2問題を同時に扱う。
- 分岐数による確率分布の差を分類器単位で吸収できる。
- ラベル別閾値より自由度が低く、過学習リスクを抑えられる。

欠点：

- 選択自由度が増え、Holdoutへの過学習リスクが高まる。
- 651カテゴリ分類器は1回のHoldoutであり、閾値の安定性をCVで確認できない。
- 学習・推論manifestと評価コードの変更が必要。

### 方針D：第一層だけRecall制約付きで選択

内容：第一層では正解経路喪失を避けるため、内部Validation Recallに事前固定の下限を設け、その範囲内でF1またはPrecisionを最大化する。下位層は別規則とする。

利点：

- 階層探索における第一層の非対称な影響を反映できる。
- 過剰予測を抑えつつ、Recallの急低下を防げる。

欠点：

- Recall下限の根拠を事前に定義する必要がある。
- 層別に異なるルールとなり、手法説明が複雑になる。
- 下流推薦F1との関係は追加実験が必要。

## 9. 判断時に決めるべき事項

### 必須判断

1. カテゴリ分類器のbest epochは、LossとF1のどちらを主基準にするか。
2. 閾値を全分類器共通0.5のままにするか、分類器単位で選択するか。
3. 第一層のRecallを、F1より優先して制約するか。
4. 651個のHoldout分類器について、1分割での閾値選択を許容するか。
5. 既存v2を正式結果として残した上で、変更版を別実験として扱うか。

### 指標の候補

| 指標 | 長所 | 短所 |
|---|---|---|
| Weighted Validation Loss | 確率全体を評価、滑らか | 最終F1と不一致、pos_weight依存 |
| micro-F1 | 既存実装にあり、全判定を集約 | 頻出ラベル優位、経路重要度を無視 |
| sample-wise F1 | 最終推薦のサンプル平均F1に近い | 少数例で変動、現行学習記録に未保存 |
| macro-F1 | 少数ラベルを重視 | 正例が少ないラベルで不安定 |
| Recall制約付きF1 | 第一層の経路喪失を抑制 | Recall下限の根拠が必要 |
| 下流API推薦F1 | 最終目的に最も近い | 評価コストと実装複雑性が高い |

## 10. 推奨する最小比較実験

全653分類器を直ちに再学習せず、以下の第一層3個だけを新規出力先で比較する。

| 代表 | 理由 |
|---|---|
| 12出力 `layer3_12_4_3` | 現在選定された階層 |
| 51出力 `layer2_51_3` | 過剰予測が大きい高分岐 |
| 4出力 `layer2_4_43` | 現行0.5が比較的良い低分岐 |

比較条件：

| 条件 | epoch選択 | 閾値 |
|---|---|---|
| 現行 | Loss最小 | 0.5 |
| B | micro-F1最大 | 0.5 |
| C | micro-F1またはsample-wise F1最大 | 分類器共通閾値を内部選択 |
| D | Recall制約付きF1最大 | 分類器共通閾値を内部選択 |

記録すべき値：

- epochごとのWeighted Validation Loss
- Precision、Recall、micro-F1、sample-wise F1
- 分類器共通閾値
- 1件当たり予測子カテゴリ数
- 正解経路喪失件数
- 不要経路追加件数
- 下流カテゴリ到達率
- 下流API推薦のsample-wise Precision、Recall、F1

## 11. データ利用ルール

| データ | 用途 |
|---|---|
| 分類器内部Train | 重み更新、pos_weight計算 |
| 分類器内部Validation/CV | epoch・閾値・学習条件選択 |
| 固定Validation100件 | 16階層構成の選定 |
| 固定Test236件 | 選定後の最終評価のみ |

禁止事項：

- Test236件の結果を見てepoch、閾値、Recall下限を選び直さない。
- 固定Validation100件を分類器内部Early Stoppingに使わない。
- 旧v1のTest値へ近づくように条件を選ばない。
- 現行v2モデル・完了記録を上書きしない。

## 12. 暫定的な推奨

現時点の証拠だけからは、方針Aの現行維持より、方針Cの「epochと分類器共通閾値を内部開発データで同時選択」を比較対象として検証する価値が高い。

ただし、いきなり正式仕様へ変更するのではなく、第一層3個の比較実験を先に行うべきである。第一層ではRecall低下が下流で回復不能なので、micro-F1最大だけを採用する方針Bを無条件に正式採用することは推奨しない。

正式判断に必要な最小情報は次の2点である。

1. epoch・閾値を内部Validationで変えたとき、正解経路喪失数と不要経路数がどう変化するか。
2. その変化が固定Validation100件の下流API推薦F1へどう影響するか。

## 13. 判断用質問

Chatで最終判断する際は、次の質問に順番に答える。

1. 研究の主目的は、確率Lossの最小化か、最終API推薦F1の最大化か。
2. 第一層について、Recallを最低どの程度維持したいか。数値根拠を内部開発データから定義できるか。
3. 閾値を分類器単位で持つことを、研究手法として許容するか。
4. Holdout 1分割で閾値まで選択する過学習リスクを許容するか。それとも第一層だけCVを追加するか。
5. 変更版を「v2の修正」と呼ぶか、「別実験v3」として現行v2と併記するか。
6. 旧v1をbaselineとして使う場合、固定評価文との重複リスクを論文・発表でどう明記するか。

## 14. 変更・検証状況

- 今回のリスク：Low。新規Markdown資料のみで、研究計算結果に影響しない。
- 新規ファイル：本資料のみ。
- 学習コード変更：なし。
- データ変更：なし。
- モデル変更：なし。
- Test236件の追加評価：なし。
- GPU追加学習：なし。
- 短時間GPU推論：内部Holdout4,383件と固定Validation100件で実施済み。終了後の残留GPUプロセスなし。
- 独立AIレビュー：未実施。本資料は同一セッション内の調査結果を整理したもの。
- epoch選択・閾値の仕様変更：Highリスク。未承認・未実装・人間の判断待ち。

## 15. 主な根拠ファイル

- `scripts/hierarchical_api_selection/api_negative_sampling/training.py`
- `scripts/inference/run_phase4_v2_hierarchy_evaluation.py`
- `data/hierarchical_api_selection/classifier_cv_v1/splits/category_classification/layer3_12_4_3/layer_01_parent_root.json`
- `results/hierarchical_api_selection/phase4_all_training_v2/classifiers/category_classification/layer3_12_4_3/layer_01_parent_root/attempt_0001/artifacts/training_results.json`
- `results/hierarchical_api_selection/phase4_all_training_v2/classifiers/category_classification/layer3_12_4_3/layer_01_parent_root/attempt_0001/artifacts/best_ratio_0_fold_01_lr_2e-05.pth`
- `results/hierarchical_api_selection/phase4_all_training_v2/classifiers/category_classification/layer3_12_4_3/layer_01_parent_root/attempt_0001/artifacts/model_weights.pth`
- `results/hierarchy/phase4_v2_fixed_eval_v1/validation/classifier_predictions/category_classification/layer3_12_4_3/layer_01_parent_root.json`
- `results/hierarchy/phase4_v2_fixed_eval_v1/test/classifier_predictions/category_classification/layer3_12_4_3/layer_01_parent_root.json`

