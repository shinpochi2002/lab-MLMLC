# v1学習設定・group分割モデルの固定評価

2026-11-19に承認された条件：固定Validation100件で全16構造を評価し、
最終API推薦のsample-wise F1の算術平均で1構造を選び、その構造だけを固定Test236件で評価する。
閾値は全分類器・全出力でsigmoid >= 0.5。同点は既存selectorと同じ構造名の昇順。
API名をマスクした、従来と同じ固定データ・正解・階層定義を使う。
Testは構造選定・閾値調整に使用しない。

## 接続方法

`scripts/inference/run_legacy_v1_group_hierarchy_evaluation.py`は、新しい学習実験専用のregistryを追加する。
推論、階層経路の探索、APIの重複除去、sample-wise指標、CSV生成は既存評価器を再利用する。
既存v1/v2評価器と保存結果を変更しない。

学習元は`results/hierarchical_api_selection/legacy_v1_recipe_group_split_on_v2_data_v1/`。
805分類器の全完了、policyと実験ID、計画fingerprint、入力/コード/cache hash、
各分類器の完了記録・重み・ラベル・学習条件の検証、summaryのモデル参照を確認する。
途中学習のモデル、旧実験モデル、別の保存先の混在は受け付けない。
推論に使うcache path/hashは、学習fingerprint内のruntimeに結び付け、外側の環境記録とも照合する。

Test前にはValidationの完了・100件・16構造・実験ID・学習fingerprint・閾値・実装hashを確認する。
選定記録を既存selectorで全16 CSVから再計算し、保存済み集計hash/平均とも照合する。
任意構造の手動指定や全構造Test比較用オプション、閾値変更オプションは提供しない。
固定分割manifestは承認済みdefaultとbyte単位のhash一致を必須とする。同一コピーは許容し、所属を変えた100/236分割は拒否する。
再開cacheは、sample keys、確率の形状・有限性・範囲、閾値によるラベル集合も検証する。

評価時の実Python・実行ファイル・Torch/Transformers等のversion・CUDA・driver/GPU識別情報・
数値計算設定を`evaluation_runtime`として実行identityに保存する。
再開時は同一環境を必須とし、ValidationからTestへ進む際も環境・deviceの一致を確認する。
不一致の場合は既存記録を書き換えず、元の環境へ戻すか新しい出力先で評価をやり直す。
CUDA用のdriver情報はnvidia-smiの読み取りで取得する。取得できない場合は推論開始前に停止する。

## 手順

学習完了前の評価dry-runは、完了モデルがないことを理由に停止する。
既存モデルへ自動的に切り替えない。
以下の本番出力先は新規でなければならない。既存結果は上書き・削除しない。
GPUでの本評価は高コスト実行の確認後に行う。

### 1. Validationの読み取り専用確認

```bash
cd /home/nakagawa/lab-MLMLC
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/inference/run_legacy_v1_group_hierarchy_evaluation.py --split validation --output results/hierarchy/legacy_v1_group_fixed_eval_v1/validation --device cuda:0
```

全805モデルのhashを確認するため、dry-runにもディスクI/Oが発生する。GPUにモデルは載せない。

### 2. Validation100件・全16構造の評価

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/inference/run_legacy_v1_group_hierarchy_evaluation.py --split validation --output results/hierarchy/legacy_v1_group_fixed_eval_v1/validation --device cuda:0 --batch-size 8 --run
```

中断した同一実行を再開する場合は同じコマンドに`--resume`を付ける。
入力・実装・モデル・バッチサイズ・deviceなどのidentityが変わっていると再開を拒否する。

### 3. Validationだけで構造を選定

Validationが`state: complete`になった後、既存の`selection.json`がないことを確認して一度だけ実行する。

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/analysis/select_hierarchy_from_validation.py --results-dir results/hierarchy/legacy_v1_group_fixed_eval_v1/validation
```

### 4. 選定構造のTest236件

まず`--run`なしで確認する。

```bash
/home/nakagawa/venvs/swallow-py312/bin/python -B scripts/inference/run_legacy_v1_group_hierarchy_evaluation.py --split test --selection results/hierarchy/legacy_v1_group_fixed_eval_v1/validation/selection.json --output results/hierarchy/legacy_v1_group_fixed_eval_v1/test --device cuda:0
```

確認後、同じコマンドに`--run`を付けて推論する。対象は選定済み1構造だけ。
Test236件は過去に参照済みの336件から事後分割された集合であり、過去に一切参照していない独立Testとは扱わない。

## 検証範囲

新規CPUテストでは805件のregistry照合の委譲、学習未完了・誤policy・誤モデル参照の拒否、
固定データを使った模擬予測によるValidation100×16→既存選定→Test236×1の流れ、
閾値0.5、既存の同点処理、選定改変と旧実験の拒否を検証する。
模擬予測の値はモデル性能ではなく、すべて一時ディレクトリへ保存する。

2026-11-26現在、学習は完了し、805ファイルと完了記録の存在を確認済み。
今回の準備では評価CLI（dry-runを含む）・GPU推論・階層選定を実行していない。
実モデル805個の全hash照合は、ユーザーが上記の読み取り専用確認コマンドを開始する時に行う。

2026-11-26の環境記録修正は、環境差でfingerprintが変わること、旧環境との不一致拒否、
CUDA初期化なしでのmetadata取得、および既存のmetadata/cache検証に絞ったCPUテスト9件でPASS、終了コード0。
評価CLIを呼ぶ正常系workflowテストは、今回の「実行しない」準備では再実行していない。
今回の追加差分の独立レビューは未実施。以前のレビューと区別する。
独立レビューと修正・再レビューの履歴は[レビュー記録](LEGACY_V1_GROUP_REVIEW.md)を参照する。
