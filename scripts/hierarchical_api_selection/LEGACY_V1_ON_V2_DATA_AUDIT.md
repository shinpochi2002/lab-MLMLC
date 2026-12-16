# v1設計・v2データ再学習の事前監査

**履歴資料**：以下は記載したSHA-256の旧分割版に対する監査である。
その後、2026-11-19のユーザー承認により両タスクのgroup/source分割へ変更し、Tokenizer互換性と重み検証を修正した。
現在の仕様と変更後の確認結果は[実行仕様書](LEGACY_V1_ON_V2_DATA.md)を参照する。

確認日：2026-11-19（日本時間）

結論：**現状は本学習の開始条件が揃っていない。** 実Tokenizerとの非互換により入力処理が失敗する。
さらに、v2の行順に旧80/20分割を適用するとカテゴリ教師の分布が大きく偏る。
学習・分割方針の変更、GPU学習、既存モデル・データ・実験結果の変更は今回実施していない。
今回の新規保存物はこの監査文書のみ。CPUテストの一時ファイルは各テストが管理した。

## 対象と確認範囲

- HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d`、branch `main`。
- ランチャー、テスト、仕様書はいずれも未追跡ファイル。既存の推論コード変更などは別の作業差分として保持した。
- 比較対象は「現存する旧v1の学習コード」。旧checkpointと当時の実行manifestの完全な対応は未確定。
- ユーザー指定：v2データ、v1の学習設計、全805分類器。正例1件の10分類器は全1件で3epochとする承認済み例外。
- 全805分類器の入力集合、933分割、1,085組の損失重みを確認した。805分類器にわたる入力の延べ行数は965,571。階層間で重複する教師を独立サンプルとして数えない。

監査対象ファイルのSHA-256：

| 対象 | SHA-256 |
|---|---|
| run_legacy_v1_on_v2_data.py | acbd00d8ad3b98059382c065f1af6e53bea1cd04db3253cad259e6f0b04d0dff |
| tests/test_legacy_v1_on_v2_data.py | 04c6d8f9827b980663c4616c04e1d4a3ef75e65e1f4658f224710ab326aad877 |
| LEGACY_V1_ON_V2_DATA.md | 973a6c07cc640959183d7e32590b178b63d7ad1953a1ee7fdf140eae14c370f8 |

## 開始前に解決する項目

### 1. 実Tokenizerで全入力経路が失敗する【実行不具合・FAIL】

現在の環境はTransformers 5.8.0。実際にロードした`BertTokenizer`には`encode_plus`がない。
`runtime_symbols()`が抽出する旧API Dataset・旧カテゴリDatasetはいずれも`__getitem__`でこのメソッドを呼ぶ。
実Tokenizerを渡して`dataset[0]`を実行し、両方で次を再現した。

```text
AttributeError: BertTokenizer has no attribute encode_plus
```

ランチャーの`fit()`はこのTokenizerをそのまま渡しているため、現在のままでは805分類器の実入力処理を開始できない。
前回のCPUテストはTokenizerをモックしており、存在しないAPIをモック側が提供していた。
dry-runもDatasetの実アクセスを行わないため、この不具合を検出しない。
修正後は実Tokenizerを使う回帰テストが必要。旧Tokenizerと現在のTokenization APIの意味・特殊トークン・padding・truncationを照合すること。

根拠：[今回のfit](run_legacy_v1_on_v2_data.py:253)、[旧API Dataset](../create_study_data_and_model/mashup_clu_mlc_nosp_nostop_category_kfold.py:48)、[旧カテゴリDataset](../create_study_data_and_model/mashup_clu_mlc_nosp_nostop_layer1.py:15)。

### 2. カテゴリ教師の行順がTrainからMashupを排除する【研究条件・要判断】

v2のmembersはAPI側の行が先に並ぶ。今回のカテゴリ分割はそのまま先頭80%をTrainにする。
結果、**第一層16分類器すべて**で次の分布になる。

| 内部分割 | API説明文 | Mashup |
|---|---:|---:|
| Train | 17,525 | 0 |
| Validation | 436 | 3,946 |

カテゴリ653分類器中453分類器のTrainにMashupが1件も含まれない。
旧保存教師の候補`layer3_12_4_3/..._12_study_data.json`（13,308件）では、先頭80%の10,646件中、現在のsource記録に対応付いたMashupが2,330件、APIが8,107件、現在のv2に対応付かない行が209件だった。
その残り2,662件は対応付いたAPIだった。この旧ファイルが当時のcheckpointの実入力だったという確証はないが、保存済み旧データと今回の行順の差は確認できる。

「80/20という分割式が同じ」と「同じ性質の教師で学習する」は区別が必要。
v2の順序を維持するか、元データの順序を復元するかなどは研究条件に関わる。
無断でshuffle・層化・group分割へ変更していない。

根拠：[prepare_job](run_legacy_v1_on_v2_data.py:83)、[旧保存教師候補](../../data/processed/studydata/layer3/layer3_12_4_3/softfill_mashup_data_new_api_category_inclu_nomash_study_data_3layer_12-4-3_12_study_data.json)。

### 3. 成果物検証に学習条件の照合漏れがある【検証不足・FAIL】

小型BERTのCPU CV経路で正常な成果物を作成した後、完了マーカー発行前の`training_results.json`を次のように変更した。

- `final_training.weight_entity_ids = ["wrong"]`
- `final_training.pos_weight = [999.0, 999.0]`

`validate_result()`は変更後も受理した。損失重みの計算対象ID・値を正式入力から再計算して照合していない。
通常のworkerは今回の全件照合で正しい重みを計算しているが、成果物検証だけでその条件を保証できない。
完了マーカー発行**後**の改変は、再開時のartifact hash照合で検出する。両者を混同しない。

根拠：[validate_result](run_legacy_v1_on_v2_data.py:309)。

### 4. 新実験を読み込む評価器が未整備【学習後の接続・未対応】

既存の`run_phase4_v2_hierarchy_evaluation.py`はv2固有の実験ID、artifact metadata、検証記録を要求する。
今回のmanifestには、その評価器が要求する`phase4_experiment_id`などがなく、そのまま接続できない。
実BERTをCPUでロードし、既存の旧推論クラスにbare state_dictをstrict loadしたところ、12出力のlogitは完全一致した。
**重みのクラス互換性は確認済み、実験registryの接続は未対応**という状態。

根拠：[既存評価器のload_registry](../inference/run_phase4_v2_hierarchy_evaluation.py:124)。

## 条件ごとの照合結果

「一致」は現存する旧コードまたは今回指定されたv2集合との一致を意味する。当時の実学習履歴の完全な再現を意味しない。

| 項目 | 結果 | 確認内容 |
|---|---|---|
| 分類器・階層・候補数 | PASS | API152＋カテゴリ653＝805、16構造、909 API候補 |
| 入力の正式manifest hash | PASS | 計画生成でカテゴリ653個・API152個の入力を正式hashと照合 |
| v2実学習集合との対応 | PASS | 全805個で、実際のv2最終学習集合からAPI負例を除いた集合と一致。不一致0 |
| API追加負例の除外 | 一致 | 空target_labelsと空説明文を除外し、旧autoルートに合わせる |
| 出力ラベル・順序 | PASS | 固定schema・入力manifestと照合。除外後も全ラベルを保持 |
| カテゴリの80/20分割式 | 一致・要判断 | 旧式と同じ。ただし行順のため上記の大きな分布差が生じる |
| API Holdout | 一致 | 旧split_with_all_labelsそのものを副作用なしでAST取得して使用 |
| API CVの条件 | 一致 | n<20かつ出力数>1、最大5-fold、shuffle、seed42 |
| API CVの実分割数 | PASS | 39分類器、計177 fold、2学習率で354選択fit |
| 学習率 | 一致 | カテゴリ・API Holdoutは2e-5、API CVは2e-5/3e-5 |
| CV条件選択の基準 | 数式一致・丸め差あり | 終了時点の平均Loss優先、同点はmicro-F1。numpy.nanmeanとstatistics.mean、F1の算術式は異なる |
| batch・長さ | 一致 | batch8、最大512、paddingとtruncation、attention_maskを使用 |
| 実Tokenizerとの接続 | FAIL | API・カテゴリともencode_plusで失敗 |
| Tokenizer資産 | PASS | 旧localとcacheのvocab/tokenizer/configファイルはbyte一致。現環境のFast/通常クラスは同じclass |
| BERT事前学習重み | PASS | 旧binとcache safetensorsの共通206テンソルが完全一致。旧binだけにある1keyはMLM decoderの共有weight |
| BERT・分類ヘッド | PASS | 実モデルCPUロード。BERT pooler→Linear、12出力を確認 |
| dtype・学習対象 | PASS | 実モデルの全parameterがfloat32、requires_grad=True |
| nominal FP32とmatmul設定 | コード一致 | 第3・4カテゴリ層は旧コード同様high、他は既定。実GPU計算は未検証 |
| BERT dropout等 | PASS | 旧local/cache config一致。dropout0.1、LayerNorm eps1e-12等を保持 |
| 損失 | 一致 | 重み付きBCEWithLogitsLoss、旧クラスの学習stepを使用 |
| 損失重みの計算値 | PASS | 1,085組すべてで旧関数・旧式とtorch.equal一致 |
| 重みの計算範囲 | 一致 | カテゴリは分割前全件、APIは各Train、API CV最終は全正例 |
| 重みのclip・0支持 | 一致・限界 | API上限100、カテゴリ上限なし。0重みを補正しない |
| 0重みの分類器 | 設計上の限界 | 69個に0重み出力、68個は全出力0。処理完了と識別能力獲得は別 |
| Optimizer設定 | 一致 | 旧HFのbetas、eps、weight_decay、bias correctionに合わせる |
| Optimizer数値比較 | PASS・FP32範囲 | 公開旧HF式に対し両lrで200step、FP32のparameterがbitwise一致。FP64の2e-5では最大3.388e-21差あり（対象dtype外） |
| Scheduler・勾配累積等 | コード一致 | scheduler追加なし、勾配累積・clip等を旧Trainerから変更する指定なし |
| Early Stopping | PASS | val_loss/min/patience3/min_delta0。CPUで悪化後の停止を再現 |
| 保存するepoch | PASS | best epochへ復元せず、停止時点のparameterをCPUテストで確認 |
| sanity validation | コード一致 | 第1・2カテゴリ層/API CV等は2、第3・4層とValidationなしは0 |
| API CV最終学習 | PASS・CPU範囲 | 2lr×2-foldの小型BERT実行後、全2件で50epoch、Validationなし、保存再読込まで確認 |
| 通常ルートの最終学習 | 一致 | Holdoutモデルを保存し、全開発データ再学習を追加しない |
| 正例1件の例外 | 承認済み差 | 10分類器は全1件で3epoch、Validationなし。0重みも保持 |
| 乱数 | 一致・非決定的 | 分割のみseed42。torch初期値・shuffle・Dropoutを固定しない |
| DataLoader等の実行環境 | 明示した差 | num_workers0、offline cache、分類器ごとに子プロセス。historical runtimeとは異なる |
| 固定評価集合の混入 | PASS | 全教師集合で除外manifestの336 entity/335本文hashとの重複0。本文hashも元説明文から再計算して確認 |
| group分離 | 旧設計の限界 | 933分割中71分割にgroup重複、延べ72group。無断で補正しない |
| Trainラベル支持 | 旧設計の限界 | 15分割でTrainに存在しない出力ラベルあり。今回の記録上はAPI CV |
| 再開・中断・既存保護 | PASS・範囲限定 | 再利用する管理層の25テスト成功。実SIGINT、子のterminate/kill/wait、破損・容量・lock・再開を確認 |
| 成果物の条件照合 | FAIL | 上記weight IDs/値の不正変更を初回完了検証が受理する |
| クラスとしての推論互換性 | PASS・代表CPU | 実BERTのbare state_dictを既存推論クラスにstrict load、logit完全一致 |
| 実験registryの評価接続 | 未対応 | v2固有の評価器へそのまま渡せない |
| 容量 | PASS | 見積352,609,449,128 bytes。既存同次元805モデルの実測352,608,339,521 bytesより全件で安全側 |
| GPU認識 | PASS | GB10認識。実GPUでのこの学習経路は未試験。compute capability警告あり |
| 全件収束・推薦性能・所要時間 | 未実施 | GPU学習をしていないため保証不可 |
| 独立レビュー | 未実施 | この文書は実装と同じセッションでの追加監査 |

旧HF Optimizerの照合元：[Transformers v4.44.2 optimization.py](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/optimization.py#L508)。当時の実行versionをこのversionと断定したものではない。

## 今回の検証実行

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B -m unittest discover -s scripts/hierarchical_api_selection/tests -p test_legacy_v1_on_v2_data.py -v
/home/nakagawa/venvs/swallow-py312/bin/python -B -m unittest discover -s scripts/hierarchical_api_selection/tests -p 'test_run_all_training*.py' -v
```

- 上記は7件＋25件＝32件PASS、終了コード0。ただし7件側のTokenizerはモックであり、実Tokenizerの成功を意味しない。
- 別途、標準入力の監査プログラムで全805入力集合、全1,085重み組、group重複、source分布、固定評価重複、資産hash、CPU実モデル互換性、200step Optimizer比較を実行。各プログラム終了コード0。
- 小型BERTのCPU CV worker統合試験：4選択fit＋50epoch最終fit、保存再読込がPASS。その成果物でweight検証漏れも再現。
- 実Tokenizer接続試験：API・カテゴリともFAILを再現。例外を捕捉して結果を記録したため、監査プログラム自体の終了コードは0。
- 最終dry plan：805分類器、1,159 fits、必要容量409,345,230,521 bytes。計画生成の成功は学習開始可能の判定と分離する。
- 本番出力ディレクトリは未作成。GPU学習・固定評価のモデル推論・既存資産の書換えは未実施。

## 次に必要な作業

1. 実Tokenizer互換性を修正し、モックを使わない回帰テストを追加する。
2. カテゴリ教師の行順とTrain/Validationのsource分布を、人間が確認した研究条件として確定する。
3. 成果物検証でweight計算対象・値・その他の学習条件を入力から再照合する。
4. 修正後の再テスト・レビューを行う。学習後の評価用registryも新実験として別途整備する。

今回の確認だけをもって、GPU本学習の実行承認や独立レビュー完了とは扱わない。
