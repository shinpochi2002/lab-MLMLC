# v1（旧モデル）：閾値0.1〜0.9での階層型API推薦

16構造それぞれについて、階層分類から末端API分類まで同じ閾値を適用する。
閾値は0.1、0.2、…、0.9の9通り、計144条件。判定は従来の実使用箇所と同じ`確率 >= 閾値`。
モデルの再学習は行わず、旧モデル・固定Test236件・API名マスク済み本文を使用する。

## 実行

```bash
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate

# 事前確認のみ。GPU推論・結果ディレクトリ作成なし
python scripts/inference/run_v1_threshold_sweep.py

# 本実行（ユーザーが実行）
python scripts/inference/run_v1_threshold_sweep.py --run
```

保存先は`results/hierarchy/v1_test_threshold_sweep_v1/`。
144条件は順番に実行する。旧評価コードはサンプル・経路ごとにモデルを読み込むため、
特に閾値0.1などでは探索経路が増え、計算時間・ログ量が大きくなる可能性がある。
所要時間は未計測。今回の準備ではGPU推論を実行していない。

## 中断後の再開

```bash
python scripts/inference/run_v1_threshold_sweep.py --run --resume
```

- 完了記録・CSVハッシュ・236件の本文と正解API・サンプル指標を検証した条件のみ再利用。
- 未完了条件は新しい`attempt_XXXX`へ出力し、既存の途中CSV・ログを保持。
- コード・データ・Python・モデルファイルの記録が変わると再開を拒否。
- 同じ保存先での同時実行はロックにより拒否。
- 別の新規保存先を使う場合は`--output results/hierarchy/v1_test_threshold_sweep_v2`などを指定。
- モデルファイルはサイズ・更新時刻で照合し、巨大な全重みの内容ハッシュは取っていない。実行中・再開前にモデルやラベルを変更しない。

## 出力

```text
v1_test_threshold_sweep_v1/
  run_manifest.json
  run_summary.json
  threshold_0.1/
    layer3_12_4_3/
      attempt_0001/
        task.json
        results.csv
        console.log
        completion.json
  ...
  threshold_0.9/
    ...
```

`results.csv`にはサンプル別の最終API推薦とPrecision・Recall・F1、
旧評価コードが出力する途中層の分類結果を保存する。
`run_summary.json`には各条件のsample-wise Precision・Recall・F1平均を保存。
全条件が終了すると`state: complete`、`completed: 144`になる。
失敗時はログの場所を表示して停止する。失敗条件に完了記録は付かない。

Validation100件でも同じ比較をする場合：

```bash
python scripts/inference/run_v1_threshold_sweep.py \
  --split validation \
  --output results/hierarchy/v1_validation_threshold_sweep_v1 \
  --run
```

Test閾値比較は感度分析として扱い、既存の選定記録を変更しない。
正式な閾値を選ぶ際はValidation等の開発データを用い、Test上の最高値を未調整の最終性能と混同しない。

## 変更と検証

- 旧2層・3層・4層評価スクリプトに`INFERENCE_THRESHOLD`環境変数を追加。未指定時は0.5。
- モデル・ラベル・データ・経路探索・API集合の集約・指標計算は既存処理を使用。
- 標準ライブラリによる事前検証：16構造 × 9閾値、Test236件、全構造の評価本文・正解API一致を確認。PASS、終了コード0。
- CPUテスト：既定値、閾値境界、全3評価スクリプトの閾値適用、CSV検証、部分出力保持、完了検証、失敗時停止、dry-run副作用なしを確認。7件PASS。
- テストコマンド：`python -m unittest scripts/hierarchical_api_selection/tests/test_v1_threshold_sweep.py`
- GPU実行と既存0.5の保存結果との実測比較：未実施。
- 独立レビュー：未実施。同一セッション内でコード・差分確認を実施。
- 研究設定の理解度確認：未実施。ユーザーは適用箇所として階層分類・末端API分類の両方を指定済み。
