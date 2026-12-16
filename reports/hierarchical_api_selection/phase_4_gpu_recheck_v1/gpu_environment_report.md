# GPU復旧確認

2026-10-22 JST。hostname：`swallow`。HEAD：`5002c91ba16d19d725c0b684fdc38a4cc37f513d`。branch：`main`。

**GPUの復旧を確認。** nvidia-smi成功、NVIDIA GB10が1枚、driver 580.178.04、nvidia-smi表示のCUDA対応上限13.0。実際のPyTorchはCUDA runtime12.8を使う。これら2つのCUDAバージョン表示を混同しない。

torch.cuda.is_available=True、device_count=1、device_name=NVIDIA GB10。CUDAから取得したtotalは128,517,992,448 byte（119.692 GiB）、取得時freeは109,518,839,808 byte（101.997 GiB）。nvidia-smiのmemory表示はNot Supportedなので、専用VRAMの実搭載量・ボード全体使用量としてこの値を転記していない。今回の表のallocated/reservedはこのプロセスのPyTorch allocatorによるピーク値である。

実行開始時に他のGPUプロセスなし。各train_one前も他PIDの計算プロセスを確認し、競合を検出しなかった。最後のGPU状態もlogsへ保存した。GPUドライバー更新、CUDA再導入、再起動、環境再構築・追加インストールは行っていない。

既存Python：`/home/nakagawa/venvs/swallow-py312/bin/python`、Python3.12.3。依存関係のimportは全件成功。

| ライブラリ | 今回のバージョン |
| --- | --- |
| PyTorch | 2.10.0+cu128 |
| torch CUDA runtime | 12.8 |
| transformers | 5.8.0 |
| pytorch_lightning | 2.2.1 |
| huggingface_hub | 1.14.0 |
| numpy | 1.26.4 |
| iterstrat | 0.1.9 |
| safetensors | 0.5.3 |

小さなCUDA Linear+BCEのforward/backward/AdamW更新はPASS。loss=0.97070646、勾配有限、重み更新あり。その後の実BERT試行でもGPU上のencoderとclassifier双方の勾配・更新を確認したので、小テンソル成功だけをGPU検証結果としていない。

## 実際に出た警告

PyTorchはGB10のcompute capability12.1に対し、このビルドの対応範囲が8.0〜12.0という警告を出した。今回の小テンソル・9件のBERT学習・checkpoint再ロード・既存推論は実行成功したが、警告は未解消であり環境の完全互換性を証明したわけではない。本格実行前の確認事項として残す。これを理由に依存関係を自動更新していない。

BERTキャッシュはローカルのbert-base-uncased snapshotをlocal_files_only=Trueで解決した。HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1、PYTHONDONTWRITEBYTECODE=1、CUBLAS_WORKSPACE_CONFIG=:4096:8を設定。ダウンロードなし。重み・tokenizer・configのSHA-256はretry1/configs/execution_plan.jsonに保存。

前回のdevice_count=0・driver通信不可は今回再現しなかった。NVIDIA GB10以外のRTX4090/A6000等での成功を主張しない。
