# v2データ・group分割を使うv1学習設定の再学習

比較資料の旧v1の学習設定を、v2の教師集合に適用する別実験。
2026-11-19の承認により、カテゴリ・APIとも分割はgroup分離とsource比率を考慮する方式へ変更した。
API少数データCVと正例1件の例外は維持し、学習率・損失・停止時点保存・最終再学習はv1に合わせる。
`phase4_all_training_v1`の再開ではなく、当時のcheckpointの完全再現でもない。
API152個とカテゴリ653個の全805分類器を対象とし、元データ、旧モデル、v2モデルを変更しない。

## 実行

```bash
cd /home/nakagawa/lab-MLMLC
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/hierarchical_api_selection/run_legacy_v1_on_v2_data.py --dry-run --device cuda:0
```

本学習は高コスト実行の確認後に次で開始する。中断後も同じコマンドで再開する。

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B -u scripts/hierarchical_api_selection/run_legacy_v1_on_v2_data.py --run --device cuda:0
```

デフォルト出力は`results/hierarchical_api_selection/legacy_v1_recipe_group_split_on_v2_data_v1/`。
旧分割版`legacy_v1_recipe_on_v2_data_v1`とは実験ID・出力先を分ける。
`--output`で新しい専用ディレクトリを指定可能。同じ出力にコード・入力・環境の異なる実験を混在させない。
各分類器の`attempt_0001/artifacts/`に重み・ラベル・使用ID・epoch履歴・重み計算対象・選択結果を保存する。
再開時は完了マーカーだけでなく全成果物のハッシュ・設定・分割を確認する。
失敗した分類器は新しいattemptでその分類器全体を再実行する。epoch途中の再開はしない。
既存のattemptと成果物は保持する。既定は分類器ごとに3試行まで。

## 学習仕様

| 項目 | 設定 |
|---|---|
| 初期値 | ローカルcacheのbert-base-uncasedを各fitで新規ロード |
| 基本設定 | batch8、最大長512、FP32、最大50epoch |
| カテゴリ教師 | classifier_cv_v1のmembers全件を使用。entity_id順に揃え、入力の行順には依存しない分割 |
| カテゴリ分割 | 全653個をgroup Holdout。約80/20、seed42、ラベルとAPI説明文/Mashupの比率を考慮 |
| カテゴリpos_weight | 分割前の全入力でneg/(pos+1e-6)を計算 |
| API教師 | api_negative_sampling_v2のmembersから空target_labelsと空説明文を除外。entity_id順に揃える |
| API通常分割 | group Holdout、約80/20・seed42。ラベル/source比率を考慮し、分割後の行移動はしない |
| API少数データ | n<20かつ出力数>1ならgroup CV、min(5,独立group数)-fold・seed42 |
| API pos_weight | 各Trainのみで計算し上限100。CV後の最終学習は全正例で再計算 |
| 学習率 | カテゴリとAPI Holdoutは2e-5。API CVは2e-5/3e-5から選択 |
| Early Stopping | val_loss最小、patience3、min_delta0 |
| 保存時点 | 停止した時点の重み。最良epochには戻さない |
| API CVの条件選択 | 最終epochのValidation Loss平均最小、同値ならmicro-F1平均最大 |
| API CV後の最終学習 | 選択lrで全正例を50epoch学習。Validation・ESなし |
| 通常ルート | Holdoutで得たモデルをそのまま保存。全データ再学習なし |
| 正例1件の10分類器 | 承認済み例外：1件全部で3epoch、Validationなし |
| Optimizer | 削除されたHF AdamWの更新式を実装。betas=(0.9,0.999)、eps=1e-6、weight_decay=0、correct_bias=True |
| 乱数 | 旧設計どおり分割のみseed42。torchの初期値・shuffle・Dropoutは固定しない |

`torch.optim.AdamW`にepsだけを合わせても、epsilonとbias correctionの位置が旧HF版と異なる。
専用Optimizerは旧更新式を使い、微小勾配のCPUテストで確認する。
旧コードはトップレベルで学習・mkdirを実行する可能性があるためimportせず、対象定義だけをASTで取得する。
現在の実行環境への対応としてDataLoaderのnum_workersは0、モデルはoffline cacheからロードする。
Transformers 5.8で廃止されたencode_plusは、同じ引数を現在のTokenizer呼び出しへ渡す互換層で対応する。
実Tokenizerを使って旧Datasetのtoken IDs・attention maskを照合する回帰テストを追加した。

## 限界と費用

groupの割当には既存pipeline.pyの副作用のないstratifyだけをASTで取得して使用する。
HoldoutのValidation group数はmax(1,min(G-1,floor(0.2G+0.5)))。行数比はgroupサイズによりずれる。
同一本文groupの分離を優先し、ラベル/source比率は近似目標とする。少数groupでは両分割への全source/ラベル出現は保証できない。
計画に各foldのsource件数、Validation行数比、Train欠落ラベルを記録する。
固定Validation100/Test236は本学習・条件選択に読み込まない。
負例比率選択や0支持補正は追加しない。

正例しかない出力のpos_weight=0も保持する。この出力には学習信号がない。
新分割の計画では68分類器に0重みの出力があり、その68分類器は全出力が0重み。
全出力が0重みの分類器でも、処理完了を有効な識別能力の獲得と解釈しない。
単一正例の3epoch例外は、旧コードのTrain0件問題を避けるための承認済み適用であり、
旧コードをそのまま実行した結果ではない。

新分割のdry-runではカテゴリHoldout653、API Holdout103、API CV39、単一正例10、計805個。
CVを含め1,159 fits。保存する最終重みは約352.6 GB（約328.4 GiB）。
CV途中の重みは保存しない。容量確認は10%の余裕＋20 GiBを加え約409.3 GBを要求する。
50epoch上限までの実行時間は未計測であり、完了時刻は保証できない。
参考として同GPUの既存v2全学習は、開始から全完了まで約12日だった。

CPUテストは合成データと小型BERTでの動作確認。実BERTのGPU学習、全805個の完走、
推薦性能、独立レビューは別の検証として扱う。

## 2026-11-19の変更後確認

- 全933分割でgroup重複0。旧分割版の71分割から解消。
- 選定構造layer3_12_4_3の第一層：TrainはAPI14,351＋Mashup3,173、ValidationはAPI3,610＋Mashup773。
- 第一層16個すべてでMashupがTrain・Validation両方に出現。
- 全カテゴリのうちTrainにMashupがない分類器は453個から3個になった。小標本のsource比率は別途確認する。
  そのうち2個は入力自体にMashupがなく、残り1個は入力のMashupが1件だけでValidationに入る。
  1件しかないsourceをgroup分離した両分割に同時に出現させることはできない。
- 17分割でTrainに未出現の出力ラベルあり。group制約と希少ラベルによる限界として記録し、無断で行を移動しない。
- 成果物検証は重みの計算対象ID・実値・各fitの学習率・epoch履歴・停止条件を再照合する。
- CPUテスト11件PASS、終了コード0。実Tokenizer、小型BERTのCV→50epoch最終学習・保存再読込、正式本文hash、workerの実version照合を含む。
- 本学習は未開始。新実験専用の評価registryを追加し、[従来と同じ固定評価の手順](LEGACY_V1_GROUP_EVALUATION.md)を整備した。
- 実学習済み805モデルの読み込み・GPU推論は未実施。CPUの模擬予測による評価手順の接続確認と区別する。

CPUテストの実行コマンド：

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B -m unittest discover -s scripts/hierarchical_api_selection/tests -p test_legacy_v1_on_v2_data.py -v
```

独立レビューと修正・再レビューの結果は[レビュー記録](LEGACY_V1_GROUP_REVIEW.md)に記録する。

## 2026-11-26の状況

11月23日03:26 JSTに全805分類器が完了。11月26日の確認でも805ファイルが存在し、完了記録はcomplete。
評価開始に向けて[評価手順](LEGACY_V1_GROUP_EVALUATION.md)を更新した。
評価CLI・GPU推論・階層選定は今回の準備では実行していない。
