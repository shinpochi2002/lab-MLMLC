"""New report generation and read-only integrity verification."""
import pathlib,json,csv,hashlib,os,subprocess,math,statistics,collections
P=pathlib.Path(__file__).resolve().parent;R=P.parents[2];Q=P/'retry1'
read=lambda p:json.loads(pathlib.Path(p).read_text())
env=read(P/'logs/gpu_environment.json');ctx=read(P/'configs/initial_context.json');summary=read(Q/'logs/training_summary.json');res=summary['results'];cfgs=read(Q/'configs/execution_plan.json')['configs'];diag=read(Q/'logs/booking_diagnostic_validation.json');tests=read(P/'logs/existing_synthetic_tests.json')
assert summary['all_primary_passed'] and all(r['status']=='PASS' for r in res)
assert summary['actual_calls']==9 and sum(r['epochs'] for r in res)==18
assert tests['passed'] and diag['passed']
def put(name,text):
    with (P/name).open('x') as f:f.write(text.strip()+'\n')
def save(name,obj):
    with (P/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
def csvsave(name,rows):
    with (P/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gib(n):return n/2**30
config={c['case']:c for c in cfgs};csvrows=[]
for x in res:
    t=x['training'];o=x['observations'];c=config[x['case']];last=t['history'][-1];best=t['best_metrics'] or {};final=x['final_refit'];diagnostic=x['case']=='api_one_positive';ets=[h['measured_epoch_seconds'] for h in o['epochs']]
    assert x['checkpoint_logits_equal'] and x['legacy_logits_equal'] and x['fixed_output_order_saved']
    row={'trial_id':x['tag'],'role':'final_refit' if final else 'extra_lr' if '_lr3e5' in x['tag'] else 'primary','gpu':'NVIDIA GB10','uid':x['uid'],'method':x['method'],'ratio':x['ratio'],'learning_rate':x['learning_rate'],'source_train_count':c['final_full_development_count'] if final else x['source_train_count'],'source_validation_count':0 if final else x['source_validation_count'],'original_fold_train_count':x['source_train_count'],'original_fold_validation_count':x['source_validation_count'],'actual_train_count':x['test_train_count'],'actual_validation_count':len(c['test_validation_ids']) if diagnostic else x['test_validation_count'],'validation_role':'diagnostic_only_not_for_selection' if diagnostic else 'none_final_refit' if final else 'early_stopping','outputs':x['outputs'],'batch_size':x['batch_size'],'max_length':x['max_length'],'precision':x['precision'],'epochs':x['epochs'],'best_epoch':t['best_epoch'],'train_one_seconds':x['train_one_seconds'],'epoch_seconds':json.dumps(ets),'mean_epoch_seconds':statistics.mean(ets),'peak_allocated_bytes':x['peak_allocated_bytes'],'peak_reserved_bytes':x['peak_reserved_bytes'],'last_train_loss':last['train_loss'],'last_validation_loss':diag['metrics']['validation_loss'] if diagnostic else last.get('validation_loss',''),'best_validation_loss':best.get('validation_loss',''),'train_positive_samples':x['train_positive_samples'],'train_negative_samples':x['train_negative_samples'],'train_zero_positive_outputs':sum(w['positive']==0 for w in t['train_label_weights']),'train_zero_negative_outputs':sum(w['negative']==0 for w in t['train_label_weights']),'checkpoint_bytes':x['checkpoint_bytes'],'checkpoint_path':x['checkpoint_path'],'checkpoint_restore':True,'logits_exact_match':True,'legacy_logits_exact_match':True,'optimizer_updates':o['optimizer_steps'],'encoder_updated':o['updated']['encoder'],'classifier_updated':o['updated']['classifier'],'status':'PASS','warning':'GB10 compute capability warning; bounded subset; helper logging warning'}
    csvrows.append(row)
csvsave('gpu_training_results.csv',csvrows)
for case in ['api_cv_multi','category_cv']:
    pair=[r for r in res if r['tag'] in [case,case+'_lr3e5']]
    assert len(pair)==2 and len({r['training']['initial_model_sha256'] for r in pair})==1
models=[]
for x in res:
    p=R/x['checkpoint_path'];h=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest();assert h==x['checkpoint_sha256'];models.append({'path':x['checkpoint_path'],'bytes':p.stat().st_size,'sha256':h,'logits_match':True,'legacy_match':True})
save('checkpoint_manifest.json',models)
existing=read(P/'configs/existing_snapshot.json');changed=[]
for rel,old in existing.items():
    p=R/rel
    if not p.exists() and not p.is_symlink():changed.append(rel);continue
    s=p.lstat();now=[s.st_size,s.st_mtime_ns,s.st_mode,os.readlink(p) if p.is_symlink() else None]
    if now!=old:changed.append(rel)
protected=[]
for version in ['group_5fold_v1','classifier_cv_v1','api_negative_sampling_v2']:
    d=read(R/'data/hierarchical_api_selection'/version/'manifests/source_manifest.json')
    for k in ['source_files','input_sha256','implementation_sha256']:
        for rel,h in d.get(k,{}).items():
            ok=hashlib.file_digest(open(R/rel,'rb'),'sha256').hexdigest()==h;assert ok,rel;protected.append(rel)
assert not changed,changed
save('logs/final_integrity.json',{'existing_files':len(existing),'existing_changes':changed,'protected_hash_checks':len(protected),'protected_hash_mismatches':[],'production_code_changed':False,'no_data_regeneration':True,'new_model_files':len(models)})
primary=[r for r in csvrows if r['role']=='primary']
brief=table(['ケース','元Train/Val','使用Train/Val','出力','epoch秒（各回）','train_one秒','最大allocated GiB'],[(r['trial_id'],f"{r['source_train_count']}/{r['source_validation_count']}",f"{r['actual_train_count']}/{r['actual_validation_count']}",r['outputs'],', '.join(f'{n:.3f}' for n in json.loads(r['epoch_seconds'])),f"{r['train_one_seconds']:.3f}",f"{gib(r['peak_allocated_bytes']):.3f}") for r in primary])
extra=table(['試行','lr','使用Train/Val','epoch','train_one秒','最大allocated GiB'],[(r['trial_id'],r['learning_rate'],f"{r['actual_train_count']}/{r['actual_validation_count']}",r['epochs'],f"{r['train_one_seconds']:.3f}",f"{gib(r['peak_allocated_bytes']):.3f}") for r in csvrows if r['role']!='primary'])
modtable=table(['ライブラリ','今回のバージョン'],[('PyTorch',env['torch']),('torch CUDA runtime',env['cuda_runtime'])]+[(k,v.get('version',v.get('error'))) for k,v in env['modules'].items()])
total=sum(x['checkpoint_bytes'] for x in res)
put('gpu_environment_report.md',f'''
# GPU復旧確認

2026-10-22 JST。hostname：`{ctx['commands']['hostname']['stdout'].strip()}`。HEAD：`{ctx['commands']['git_head']['stdout'].strip()}`。branch：`{ctx['commands']['git_branch']['stdout'].strip()}`。

**GPUの復旧を確認。** nvidia-smi成功、NVIDIA GB10が1枚、driver 580.178.04、nvidia-smi表示のCUDA対応上限13.0。実際のPyTorchはCUDA runtime12.8を使う。これら2つのCUDAバージョン表示を混同しない。

torch.cuda.is_available=True、device_count=1、device_name=NVIDIA GB10。CUDAから取得したtotalは{env['devices'][0]['total_bytes']:,} byte（{gib(env['devices'][0]['total_bytes']):.3f} GiB）、取得時freeは{env['devices'][0]['free_bytes']:,} byte（{gib(env['devices'][0]['free_bytes']):.3f} GiB）。nvidia-smiのmemory表示はNot Supportedなので、専用VRAMの実搭載量・ボード全体使用量としてこの値を転記していない。今回の表のallocated/reservedはこのプロセスのPyTorch allocatorによるピーク値である。

実行開始時に他のGPUプロセスなし。各train_one前も他PIDの計算プロセスを確認し、競合を検出しなかった。最後のGPU状態もlogsへ保存した。GPUドライバー更新、CUDA再導入、再起動、環境再構築・追加インストールは行っていない。

既存Python：`{env['executable']}`、Python3.12.3。依存関係のimportは全件成功。

{modtable}
小さなCUDA Linear+BCEのforward/backward/AdamW更新はPASS。loss={env['tensor_probe']['loss']:.8f}、勾配有限、重み更新あり。その後の実BERT試行でもGPU上のencoderとclassifier双方の勾配・更新を確認したので、小テンソル成功だけをGPU検証結果としていない。

## 実際に出た警告

PyTorchはGB10のcompute capability12.1に対し、このビルドの対応範囲が8.0〜12.0という警告を出した。今回の小テンソル・9件のBERT学習・checkpoint再ロード・既存推論は実行成功したが、警告は未解消であり環境の完全互換性を証明したわけではない。本格実行前の確認事項として残す。これを理由に依存関係を自動更新していない。

BERTキャッシュはローカルのbert-base-uncased snapshotをlocal_files_only=Trueで解決した。HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1、PYTHONDONTWRITEBYTECODE=1、CUBLAS_WORKSPACE_CONFIG=:4096:8を設定。ダウンロードなし。重み・tokenizer・configのSHA-256はretry1/configs/execution_plan.jsonに保存。

前回のdevice_count=0・driver通信不可は今回再現しなかった。NVIDIA GB10以外のRTX4090/A6000等での成功を主張しない。
''')
loss_table=table(['ケース','最終Train loss','最終Val loss','best epoch','Train正/負サービス'],[(r['trial_id'],f"{r['last_train_loss']:.6f}",f"{r['last_validation_loss']:.6f}" if isinstance(r['last_validation_loss'],(float,int)) else 'なし',r['best_epoch'] if r['best_epoch'] is not None else '選択なし',f"{r['train_positive_samples']}/{r['train_negative_samples']}") for r in primary])
put('gpu_validation_report.md',f'''
# 代表分類器のGPU検証

**基本動作は6分類器すべてPASS。通常設定batch8・max_length512・FP32を維持し、OOM0件。** 実行は既存training.train_oneであり、新たなBERT学習ループは実装していない。代表1Fold、API比率1、Train最大16・Val最大8というGPU動作確認用の縮小範囲である。

## 代表6件の実測

{brief}
bookingのVal8は別途GPUで実行した負例のみの診断評価であり、train_oneのValは0として条件選択・Early Stoppingを行っていない。元Validation792件を8件へ縮小して読み、診断lossは有限だった。診断評価自体の時間{diag['elapsed_seconds']:.3f}秒は上表のtrain_one秒に含めない。

{loss_table}
全件で、ローカルBERT初期化、モデル/入力cuda:0転送、有限BCEWithLogitsLoss、encoder/classifier勾配の有限かつ非0、双方のAdamW更新、指定lrの反映、固定出力次元、Train由来pos_weight、保存・再ロード、GPU上のlogits完全一致、既存推論クラスのstrict loadとlogits完全一致を確認した。閾値は既存のSigmoid>=0.5のまま。

全クラスのTrain正/負件数と重みは各result.jsonのtraining.train_label_weightsに記録した。mappingは縮小Train16件で52出力中37出力の正例が0となり、既存safe_weightsの補正1.0が適用された。全件データの支持不足だとは解釈しない。固定出力を縮小しなかったこと、および37出力でも有限lossで実行できたことを確認しただけで、全出力を十分に学習したとは主張しない。

## 追加の選択・最終再学習接続

{extra}
api_cv_multiとcategory_cvでlr3e-5を追加し、lr2e-5と同一初期state hashを確認。実GPUの最良Val loss・best_epochを既存choose_configへ渡し、両ケースともこの限定データではlr3e-5・epoch2が選ばれ、JSONへ保存された。APIはratio1のみ・1Fold・縮小データの接続確認であり、本番の負例比率最適化・全CV選択結果ではない。

category_cv_finalはload_classifierのfinal_training IDs全12件を使用し、選ばれたlr3e-5・2epochで事前学習BERTから初期化し直した。Fold重みを最終学習の初期値にしていない。ESなしで学習し、最終model_weights.pthを保存、GPU再ロードと既存推論に一致した。本格全653モデルの学習ではない。

## Early Stoppingの確認範囲

Validationありのケースでは最良epochと最良state hashが記録され、既存train_one内部の復元検査に成功した。api_cv_multi、api_single_output、category_holdoutはbest epoch1・実行2epochで、後の重みから最良重みへ実際に復元してからcheckpointを保存した。mappingとcategory_cvはbest epoch2だった。

2epoch制限のためpatience3による停止発火はGPUでは未検証。既存のCPU合成テストを今回再実行し、best epoch2・停止epoch5・最良重み復元を確認した。合成モデル・Validation値のモックによる検証と実BERT GPU検証は分けて扱う。既存テスト5件はPASS、失敗/skip0。停止を発火させるための長時間BERT学習は実施していない。

## 計測値の範囲

train_one秒は関数呼出し直前から復元を含む返却までで、初期ロード・tokenize・初期hash・実学習・Validation・best重みコピー/復元を含む。checkpointのディスク書込・再ロード・旧推論照合は含まない。epoch秒は最初のTrain forward直前から既存epoch JSON出力までで、Train・Val・best stateコピー/hashを含む観測値。初回入力転送・DataLoader先頭取出しは開始前で、純粋なGPU kernel時間でもない。同期と観測hookの負荷も含む。

allocated最大は{max(r['peak_allocated_bytes'] for r in csvrows)/2**30:.3f} GiB、reserved最大は{max(r['peak_reserved_bytes'] for r in csvrows)/2**30:.3f} GiB。いずれもtrain_one区間のプロセス内ピークで、checkpoint再ロードを含むプログラム全体・他プロセス・GB10全体のメモリピークではない。

ここで得た少数サンプルの秒数・メモリを全件や全3,405回へ外挿していない。実データ全件での完走・全Foldの動作・長期収束・推薦性能は未検証。固定Validation100/Test236、階層推薦評価は一切使用していない。

## 計測補助のエラーと復旧

初回6呼出しは今回作成したEpochStreamにisattyがなく、tokenizer初期化中に停止した。GPU学習epochは0。既存実装のエラーではない。初回補助コード・config・例外ログは保持し、今回の補助だけに端末メソッドを加え、別retry1出力で再実行した。

再実行は9呼出し・合計18epochすべてPASS。初回6と合わせて15呼出しで、事前の最大18呼出し以内。OOM再試行やbatch変更は不要だった。再実行ログには、Transformersのloggerが観測用の閉じたstreamを参照したLogging errorが18回残った。これは後続のロード警告の表示先による補助処理由来で、BERT処理・state復元・logits一致はすべて成功している。失敗を隠さず記録し、ログを整えるためだけの追加BERT学習は行っていない。
''')
cktable=table(['試行','容量byte','GPU再ロードlogits','旧推論logits'],[(x['tag'],f"{x['checkpoint_bytes']:,}",'完全一致','完全一致') for x in res])
put('checkpoint_report.md',f'''
# checkpoint・保存容量

## 今回の実ファイル

{cktable}
新規9モデルの合計は{total:,} byte（{total/10**9:.3f} GB、{gib(total):.3f} GiB）。別の専用 `results/hierarchical_api_selection/phase_4_gpu_recheck_v1/retry1/` 以下へ保存した。全モデルのSHA-256・容量・パスはcheckpoint_manifest.json。初回の失敗側にはconfig/例外だけがあり、学習重みはない。

Validationありの試行はbest_model.pth、booking固定設定と最終全12件学習はmodel_weights.pthを保存。各々に固定順api_labels.jsonまたはcategory_labels.jsonを保存した。重みは裸のbert.* / classifier.* state_dictで、実GPU上の再ロード、strict load、同一入力のlogits完全一致、既存推論クラスとの完全一致を確認した。

## 既存本番runの保存仕様

既存training.runは各epochごとにディスク保存する方式ではなく、train_one内で最良重みをCPUメモリに保持し復元した後、比率×Fold×lrごとに1個保存する。本格runはすべての条件の最良checkpointを永続保持し、その後最終全開発モデルを別保存する。API固定設定55件は条件選択なしで最終モデルを保存する。optimizerやschedulerの状態は保存せず、完全な途中再開checkpointではない。

前回算出した条件選択2,600＋最終805の全保持は約1.49 TB、最終805のみでは約353 GBという規模は変わらない。今回の実checkpointは1個438,013,421〜438,170,285 byteで、その見積もりと整合した。新たに全モデル分のファイルは生成していない。

既存CLIにはfinal-only/selected-only保持引数がなく、runの戻り後には条件checkpointが既に保存されている。スモークは2番目lrのディスク保存を省くが、データ/長さも縮小する別モードなので本番の保持削減手段として使わない。既存runを完全に無変更で起動しながら保持量だけを指定する公開設定は確認できなかった。

## 最小限の変更案（今回は未実装）

将来必要なら既存runの保存分岐にopt-inの保持policy引数を加え、最終モデルだけ、または選択条件のモデルだけを永続保存する。入力/コードhash、seed、全条件のhistory・best_epoch・最良state hash・選択理由・最終モデルは維持する。研究上の選択規則、損失、最終BERT再初期化は変えない。既存既定動作は維持し、将来の新規出力だけに適用する案である。

既存モデルや過去checkpointの自動削除・整理・移動・圧縮は実装も実行もしていない。今回も9試行分を保持して監査できるようにした。
''')
ratio_rows=list(csv.DictReader(open(Q/'negative_ratio_connection.csv')))
short=[x for x in ratio_rows if x['shortage']=='True'];short_uids=sorted({x['uid'] for x in short})
ratio_table=table(['UID','比率','用途','正例','負例','実比率'],[(x['uid'],x['ratio'],x['fold_id'],x['positive'],x['negative'],f"1:{float(x['actual_ratio']):.4f}") for x in short])
put('phase_4_gpu_recheck_report.md',f'''
# Phase 4 GPU復旧後の事前検証 実行報告

実施日：2026-10-22 JST。総合判定：**WARNING**。既存学習コードによる代表6分類器の実BERT GPU基本動作はすべて成功した。本格学習は開始していない。

GB10に対するPyTorchのcompute capability警告、全件/他Fold/長時間実行が未確認であること、checkpoint保持量の判断が残るため、無条件のPASSとはしない。既存実装を全面改修する必要は検出されなかった。現環境で小規模GPU学習を実行できることは確認できており、今回の確認範囲でFAILとなる本番コードの不具合は検出していない。

## 1. GPUと代表分類器

NVIDIA GB10 1枚、driver580.178.04、PyTorch{env['torch']}、CUDA runtime{env['cuda_runtime']}。小テンソルから実BERTまでGPU上でforward/backward/optimizer更新を確認。詳細は[gpu_environment_report.md](gpu_environment_report.md)。

{brief}
batch8、max_length512、FP32、seed42、API比率1、1Fold・最大2epoch。元件数と縮小使用件数を区別した。bookingのValは診断用途のみ。全9試行の詳細は[gpu_training_results.csv](gpu_training_results.csv)、各loss・ESとメモリの測定範囲は[gpu_validation_report.md](gpu_validation_report.md)。

## 2. 既存実装を維持して実行した範囲

既存training.verify_inputs、load_classifier、bounded_subset、train_one、safe_weights、choose_config、encode、evaluate、model_class、legacy_inference_classを再利用した。BERT学習ループ・損失・optimizer設定・seed・固定出力順・既存分割・推論コードの変更は0件。検証では外側の観測hookで時刻、forward形状、勾配、更新を記録し、元メソッドへ引数をそのまま渡した。hookは試行後に解除した。

追加したのは本新規報告ディレクトリ内のGPU検証補助・集計スクリプト・ログ・config・CSV/Markdownと、専用resultsディレクトリ内の9モデル・label JSON・resultである。既存Phase1〜3、前回Phase4、既存学習/推論コードは保持した。初回補助のisatty欠落を直したことと、本番コードを変更したことを混同しない。

予定は9 train_one呼出し・各最大2epoch、OOM時のbatch4限定再試行を含め最大18呼出し/36epochと事前記録した。初回補助によるBERT前失敗6件を含め実際は15呼出し、実BERT学習はretry1の9件・18epoch。各試行前に条件を保存し、50epochや全分類器へ進むコードは呼ばなかった。

## 3. 最良epoch・保存復元・推論

5種類の主ケースでValidation Lossとbest epochを記録し、最良重み復元に成功。うち3ケースで2epoch目より1epoch目が最良となり、以前の重みへ実GPUで復元した。bookingは既存fixed_configなので開発評価による選択なし。

9モデルすべてのGPU再ロードlogitsと既存推論クラスのlogitsが同一入力で完全一致し、固定ラベル順も一致した。patience3の停止発火はGPU2epochでは未検証、既存のCPU合成停止テストは今回再実行してPASS。この違いを報告に記載した。

## 4. 負例比率・lr・epoch・最終再学習接続

API152分類器について生成済み1/3/5比率ファイルを全件読み、Validation ID一致、Train正例集合一致、正負件数を確認した。全{len(ratio_rows):,}行の比率×Fold/final記録は[negative_ratio_connection.csv](retry1/negative_ratio_connection.csv)。条件に応じてTrain集合・件数が切り替わる。データ再生成・再サンプリングは行っていない。

不足の全件は以下。mappingはratio3と5で同じ負例上限に達し、socialのratio5も不足する。新しいエラーではなく保存データの上限であり、実比率を添えて解釈する必要がある。

{ratio_table}
API CVとカテゴリCVで実際のlr2e-5/3e-5のloss・best_epochを既存choose_configへ渡し、限定試行の選択結果を保存した。2lrで初期重みhashは一致。選択lrは両ケース3e-5・epoch2だったが、1Fold/縮小データの実行接続確認であり本番の最適条件ではない。API比率選択は今回はratio1だけの候補に限定し、比率3/5との性能比較は行っていない。既存の選択規則の合成テストもPASS。

カテゴリCVの全開発12件を、選択lr/epochと新規BERT初期化で最終再学習し、保存・再ロードまで実行した。APIのfinal_trainingは既存loaderで全3比率とも参照・正負件数を確認した。残る97選択対象は3比率×2lr×全Fold、55固定設定はratio1/lr2e-5/epoch10という本番経路を変更していない。

## 5. 実測と容量

主6件のtrain_one呼出しは{min(r['train_one_seconds'] for r in primary):.3f}〜{max(r['train_one_seconds'] for r in primary):.3f}秒。epoch観測は{min(e for r in primary for e in json.loads(r['epoch_seconds'])):.3f}〜{max(e for r in primary for e in json.loads(r['epoch_seconds'])):.3f}秒で、縮小データの値である。PyTorch allocatedピークは最大{max(r['peak_allocated_bytes'] for r in csvrows)/2**30:.3f} GiB、reservedピークは最大{max(r['peak_reserved_bytes'] for r in csvrows)/2**30:.3f} GiB。全件・全3,405回の時間や容量へ外挿していない。

checkpointは9個、約{total/10**9:.3f} GB。今回の実ファイルと既存本番保持仕様・変更案は[checkpoint_report.md](checkpoint_report.md)。全条件の最良モデルを保持する現コードは、最終805モデル約353 GBに加えて条件選択分も保存し総約1.49 TBとなる。削除処理や新しい自動整理機能は追加していない。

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

開始HEAD `{ctx['commands']['git_head']['stdout'].strip()}`、作業ツリー差分・未追跡・ignoreをlogsへ記録。終了時の既存{len(existing):,}ファイルmetadata変更0、既存入力/コード{len(protected):,}hash一致。既存モデル全体のビット単位hash照合ではないが、既存モデルを上書き・削除する操作は行っていない。生成モデル9件は全内容hashを確認。

各試行の全entity IDs・本文参照元・label順・code/cache hashは[execution_plan.json](retry1/configs/execution_plan.json)と専用resultsのconfig.json/result.json。実ログ・epoch実測はretry1/logsおよび各result.json。初回失敗コードはgpu_recheck_initial.py、修正版はgpu_recheck.pyで保持した。再実行すると既存出力との衝突で停止するため、再検証は必ず新規出力先を用いる。

別セッションでの独立レビューは未実施。自己点検を独立レビュー完了と呼ばない。AGENTS.mdの理解度確認に対し、ユーザーから「少数サンプルでできているなら基本的に全件もうまく行くと考えたい」と回答を受け、基本動作の有力な根拠にはなる一方、全件の完走・収束・性能の保証とは区別する必要を説明した。全本格学習の開始承認とは解釈していない。

## 8. 本格学習へ進めるか

**GPU基本動作と既存コードの再利用可能性は確認できた。総合WARNINGとして、本格学習前にGB10/PyTorch警告とcheckpoint保持方針を確認・判断することを推奨する。** 小規模試行に成功したため、GPU利用不能だった前回のFAIL理由は解消した。既存コードの全面書換えやデータ再生成は不要。

本検証は推薦性能・収束・全分類器の長時間学習成功を保証しない。本格学習は開始せず、今回の報告で作業を終了する。全152 API・653カテゴリの本格学習、全16階層の評価、固定Validation100/Test236による性能評価・選択、パレート作成、階層再構築は実施していない。
''')
save('validation_summary.json',{'overall':'WARNING','primary_cases_passed':6,'gpu_training_calls_successful':9,'preliminary_helper_failures':6,'combined_calls':15,'gpu_epochs':18,'batch_size':8,'max_length':512,'precision':'FP32','oom':0,'checkpoint_and_legacy_exact_match':9,'production_code_changes':0,'existing_file_changes':0,'protected_hash_checks':len(protected),'production_training_started':False,'fixed_evaluation_used':False,'independent_review':'not performed'})
files={str(p.relative_to(P)):{'bytes':p.stat().st_size,'sha256':hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()} for p in P.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'}
save('artifact_manifest.json',{'files':files,'models_manifest':'checkpoint_manifest.json','total_report_bytes_excluding_self':sum(v['bytes'] for v in files.values()),'status':'WARNING'})
print(json.dumps({'primary_passed':6,'successful_gpu_calls':len(res),'checkpoint_bytes':total,'report_files':len(files)+1,'existing_changes':len(changed),'status':'WARNING'},ensure_ascii=False))
