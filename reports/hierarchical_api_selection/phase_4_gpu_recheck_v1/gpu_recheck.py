"""Bounded GPU checks using existing train_one. No new BERT training loop."""
import os,sys,pathlib,json,csv,time,contextlib,math,traceback,hashlib,gc,subprocess
sys.dont_write_bytecode=True
BASE=pathlib.Path(__file__).resolve().parent;ROOT=BASE.parents[2]
P=BASE/'retry1';P.mkdir(exist_ok=False);(P/'logs').mkdir();(P/'configs').mkdir()
paths=json.load(open('/tmp/phase4_gpu_recheck_paths.json'));M=pathlib.Path(paths['model'])/'retry1';M.mkdir(exist_ok=False)
sys.path.insert(0,str(ROOT/'scripts/hierarchical_api_selection/api_negative_sampling'))
import training as tr
from pipeline import POLICY,OUTPUT,PHASE_ONE,PHASE_TWO
import torch
from huggingface_hub import snapshot_download
torch.set_num_threads(2)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,obj):
    with pathlib.Path(p).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def csvwrite(p,rows):
    with pathlib.Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
env=read(BASE/'logs/gpu_environment.json')
if not env.get('tensor_probe',{}).get('passed'):raise RuntimeError('CUDA probe failed: no BERT tests allowed')
tr.verify_inputs(OUTPUT)
cache=pathlib.Path(snapshot_download('bert-base-uncased',local_files_only=True))
cases=[('api_cv_multi','api_classification/category_internet_things'),('api_holdout_multi','api_classification/category_mapping'),('api_single_output','api_classification/category_content'),('api_one_positive','api_classification/category_booking'),('category_holdout','category_classification/layer2_4_43/layer_01_parent_root'),('category_cv','category_classification/layer3_12_6_2/layer_03_parent_5_3')]
configs=[];loaded={}
for case,uid in cases:
    obj,ratios,lookup,targets=tr.load_classifier(uid,OUTPUT);r=1 if uid.startswith('api_') else 0;fold=ratios[r]['folds'][0]
    train=tr.bounded_subset(fold['train_entity_ids'],targets,16);val=tr.bounded_subset(fold['validation_entity_ids'],targets,8)
    assert not set(train)&set(val)
    cfg={'case':case,'uid':uid,'ratio':r,'fold_id':fold['fold_id'],'method':obj['partition']['method'],'selection_enabled':obj['partition'].get('selection_enabled',True),'source_train_count':len(fold['train_entity_ids']),'source_validation_count':len(fold['validation_entity_ids']),'test_train_ids':train,'test_validation_ids':val,'output_labels':obj['output_labels'],'batch_size':8,'max_length':512,'precision':'FP32','max_epochs':2,'learning_rate':2e-5,'subset_helper':'existing training.bounded_subset; no resplitting','final_full_development_count':len(ratios[r]['final_training']['train_entity_ids'])}
    configs.append(cfg);loaded[case]=(obj,ratios,lookup,targets)
plan={'purpose':'GPU functional checks, not research hyperparameter selection or production training','preliminary_failed_calls_before_BERT':6,'retry_reason':'new observer stdout lacked isatty; existing production code unchanged','primary_cases':6,'extra_lr_cases':['api_cv_multi','category_cv'],'extra_final_refit_case':'category_cv','planned_train_one_calls':9,'maximum_epochs_per_call':2,'planned_maximum_total_epochs':18,'oom_policy':'at most one retry per planned call with batch_size=4, unchanged length512; second failure stops that call','hard_maximum_calls_in_this_retry':12,'hard_maximum_calls_combined_with_preliminary':18,'hard_maximum_total_epochs_combined':36,'folds_per_case':1,'api_gpu_ratios':[1],'fixed_evaluation_used':False,'seed':42,'model':str(cache),'CUBLAS_WORKSPACE_CONFIG':os.getenv('CUBLAS_WORKSPACE_CONFIG'),'configs':configs,'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/hierarchical_api_selection/api_negative_sampling/training.py',ROOT/'scripts/hierarchical_api_selection/api_negative_sampling/pipeline.py',ROOT/'scripts/inference/mashup_dis_nosp_category_api.py']},'cache_sha256':{p.name:sha(p) for p in cache.iterdir() if p.is_file()},'runtime_observers':'forward/gradient/optimizer hooks and stdout epoch timestamp; no loss, labels, optimizer settings, model outputs or seed are changed'}
write(P/'configs/execution_plan.json',plan)
# Check all saved API ratios without generating data or running selection fits.
ratio_rows=[];api_manifest=read(OUTPUT/'manifests/classifier_manifest.json')['classifiers']
for e in api_manifest:
    obj=read(OUTPUT/e['path']);members={m['entity_id']:m for m in obj['members']};prev={};vals={}
    for ratio in [1,3,5]:
        rr=read(OUTPUT/e['ratios'][str(ratio)]['path'])
        for f in rr['folds']+[dict(rr['final_training'],fold_id='final_refit')]:
            fid=f['fold_id'];ids=f['train_entity_ids'];pos=sum(bool(members[x]['target_labels']) for x in ids);neg=len(ids)-pos;va=f.get('validation_entity_ids',[]);ps={x for x in ids if members[x]['target_labels']}
            assert neg==f['negative_sampling']['actual_negatives']
            if ratio==1:prev[fid]=ps;vals[fid]=va
            else:assert prev[fid]==ps and vals[fid]==va
            ratio_rows.append({'uid':e['classifier_uid'],'ratio':ratio,'fold_id':fid,'train':len(ids),'positive':pos,'negative':neg,'actual_ratio':neg/pos,'validation':len(va),'shortage':f['negative_sampling']['shortage'],'selection_enabled':obj['partition']['selection_enabled']})
csvwrite(P/'negative_ratio_connection.csv',ratio_rows)
class EpochStream:
    def __init__(self,log,obs):self.log=log;self.obs=obs;self.buffer=''
    def write(self,s):
        self.log.write(s);self.log.flush();self.buffer+=s
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            try:row=json.loads(line)
            except Exception:continue
            if isinstance(row,dict) and 'epoch' in row and 'train_loss' in row:
                torch.cuda.synchronize();now=time.perf_counter();row['measured_epoch_seconds']=now-self.obs['epoch_start'];self.obs['epochs'].append(row);self.obs['epoch_start']=None
        return len(s)
    def flush(self):self.log.flush()
    def isatty(self):return False
    def fileno(self):return self.log.fileno()
    @property
    def encoding(self):return 'utf-8'
@contextlib.contextmanager
def observe(obs):
    orig_class=tr.model_class;orig_step=torch.optim.AdamW.step;handles=[]
    def factory():
        cls=orig_class()
        def build(*args,**kw):
            model=cls(*args,**kw)
            def pre(module,args):
                if module.training and obs['epoch_start'] is None:
                    torch.cuda.synchronize();obs['epoch_start']=time.perf_counter()
            def forward(module,args,out):
                obs['forward_calls']+=1;obs['logit_shapes'].append(list(out.shape));obs['model_device']=str(next(module.parameters()).device);obs['input_device']=str(args[0].device)
            handles.append(model.register_forward_pre_hook(pre));handles.append(model.register_forward_hook(forward))
            for label,param in [('classifier',model.classifier.weight),('encoder',model.bert.pooler.dense.weight)]:
                def gradient(g,label=label):
                    if label not in obs['gradients']:obs['gradients'][label]={'finite':bool(torch.isfinite(g).all()),'nonzero':bool(torch.any(g!=0))}
                    return None
                handles.append(param.register_hook(gradient))
            obs['_model']=model;return model
        return build
    def step(optimizer,*args,**kwargs):
        first=obs['optimizer_steps']==0;model=obs['_model']
        if first:
            obs['optimizer_learning_rates']=[g['lr'] for g in optimizer.param_groups]
            classifier=model.classifier.weight.detach().clone();encoder=model.bert.pooler.dense.weight.detach().clone()
        result=orig_step(optimizer,*args,**kwargs)
        if first:obs['updated']={'classifier':not torch.equal(classifier,model.classifier.weight.detach()),'encoder':not torch.equal(encoder,model.bert.pooler.dense.weight.detach())}
        obs['optimizer_steps']+=1
        return result
    tr.model_class=factory;torch.optim.AdamW.step=step
    try:yield
    finally:
        tr.model_class=orig_class;torch.optim.AdamW.step=orig_step
        for h in handles:h.remove()
        obs.pop('_model',None)
all_results=[];attempts=[]
def execute(cfg,lr,tag,final_ids=None,epochs=2):
    obj,ratios,lookup,targets=loaded[cfg['case']];labels=obj['output_labels'];ids=final_ids if final_ids is not None else cfg['test_train_ids'];use_val=final_ids is None and cfg['selection_enabled'];va=cfg['test_validation_ids'] if use_val else []
    resultdir=M/tag;resultdir.mkdir(exist_ok=False)
    write(resultdir/'config.json',dict(cfg,learning_rate=lr,actual_train_ids=ids,validation_ids_for_es=va,epochs=epochs,final_refit=final_ids is not None))
    model=None
    for attempt,batch in enumerate([8,4],1):
        if attempts and len(attempts)>=12:raise RuntimeError('Hard attempt limit including 6 preliminary failures')
        proc=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
        other=[x.strip() for x in proc.stdout.splitlines() if x.strip().isdigit() and int(x.strip())!=os.getpid()]
        if other:raise RuntimeError('Other GPU processes appeared: '+str(other))
        obs={'epochs':[],'epoch_start':None,'forward_calls':0,'logit_shapes':[],'gradients':{},'optimizer_steps':0};torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        attempt_row={'tag':tag,'attempt':attempt,'batch_size':batch,'epochs_cap':epochs,'train_count':len(ids),'validation_count':len(va),'status':'STARTED'};attempts.append(attempt_row)
        with (P/'logs'/'attempt_events.jsonl').open('a') as ev:ev.write(json.dumps(attempt_row)+'\n')
        try:
            with (P/'logs'/f'{tag}_attempt{attempt}.log').open('x') as log:
                stream=EpochStream(log,obs)
                with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(log),observe(obs):
                    model,info=tr.train_one(str(cache),labels,ids,va,lookup,targets,lr,epochs,device='cuda:0',max_length=512,batch_size=batch,early_stop=bool(va))
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            peak_alloc=torch.cuda.max_memory_allocated();peak_reserved=torch.cuda.max_memory_reserved()
            assert obs['optimizer_steps']==math.ceil(len(ids)/batch)*len(info['history'])
            assert obs['updated']['classifier'] and obs['updated']['encoder']
            assert all(g['finite'] and g['nonzero'] for g in obs['gradients'].values()) and len(obs['gradients'])==2
            assert obs['optimizer_learning_rates']==[lr]
            assert obs['model_device']=='cuda:0' and obs['input_device']=='cuda:0'
            assert all(sh[1]==len(labels) for sh in obs['logit_shapes'])
            assert all(math.isfinite(h['train_loss']) and (not va or math.isfinite(h['validation_loss'])) for h in info['history'])
            assert info['train_label_weights']==tr.safe_weights([targets[e] for e in ids],labels)
            assert not va or info['best_weights_restored']
            ckpt=resultdir/('model_weights.pth' if final_ids is not None or not cfg['selection_enabled'] else 'best_model.pth')
            model.eval();final_hash=tr.state_hash(model)
            assert final_hash!=info['initial_model_sha256']
            with ckpt.open('xb') as f:torch.save(model.state_dict(),f)
            write(resultdir/('api_labels.json' if obj['task']=='api_classification' else 'category_labels.json'),labels)
            _,_,Tokenizer=tr.imports();tok=Tokenizer.from_pretrained(str(cache),local_files_only=True);enc=tok(lookup[ids[0]]['description'],return_tensors='pt',padding='max_length',max_length=512,truncation=True,return_token_type_ids=False);a=enc['input_ids'].cuda();b=enc['attention_mask'].cuda()
            with torch.no_grad():before=model(a,b).detach().cpu()
            del model;model=None;gc.collect();torch.cuda.empty_cache()
            reloaded=tr.model_class()(str(cache),len(labels)).cuda();reloaded.load_state_dict(torch.load(ckpt,map_location='cuda:0',weights_only=True),strict=True);reloaded.eval()
            with torch.no_grad():after=reloaded(a,b).detach().cpu()
            assert torch.equal(before,after),'GPU checkpoint logits mismatch'
            assert tr.state_hash(reloaded)==final_hash
            del reloaded;gc.collect();torch.cuda.empty_cache()
            legacy=tr.legacy_inference_class()(str(cache),len(labels)).cuda();legacy.load_state_dict(torch.load(ckpt,map_location='cuda:0',weights_only=True),strict=True);legacy.eval()
            with torch.no_grad():legacy_out=legacy(a,b).detach().cpu()
            assert torch.equal(before,legacy_out),'Legacy GPU logits mismatch'
            del legacy,a,b;gc.collect();torch.cuda.empty_cache()
            diagnostic=None
            if not cfg['selection_enabled'] and final_ids is None:
                # No tuning or best-epoch selection on negative-only diagnostic validation.
                diagnostic={'validation_ids':cfg['test_validation_ids'],'positive_samples':sum(bool(targets[e]) for e in cfg['test_validation_ids']),'used_for_selection':False,'evaluated':False}
            result={'tag':tag,'case':cfg['case'],'uid':cfg['uid'],'ratio':cfg['ratio'],'method':cfg['method'],'source_train_count':cfg['source_train_count'],'source_validation_count':cfg['source_validation_count'],'test_train_count':len(ids),'test_validation_count':len(va),'saved_validation_subset_count':len(cfg['test_validation_ids']),'outputs':len(labels),'batch_size':batch,'max_length':512,'precision':'FP32','learning_rate':lr,'epochs':len(info['history']),'train_one_seconds':elapsed,'peak_allocated_bytes':peak_alloc,'peak_reserved_bytes':peak_reserved,'checkpoint_bytes':ckpt.stat().st_size,'checkpoint_path':str(ckpt.relative_to(ROOT)),'checkpoint_sha256':sha(ckpt),'checkpoint_logits_equal':True,'legacy_logits_equal':True,'fixed_output_order_saved':read(resultdir/('api_labels.json' if obj['task']=='api_classification' else 'category_labels.json'))==labels,'status':'PASS','observations':obs,'training':info,'diagnostic_validation':diagnostic,'final_refit':final_ids is not None,'final_initialization_fresh':final_ids is not None,'inference_logits':before.tolist(),'train_positive_samples':sum(bool(targets[e]) for e in ids),'train_negative_samples':sum(not targets[e] for e in ids)}
            if final_ids is not None:assert set(ids)==set(ratios[cfg['ratio']]['final_training']['train_entity_ids'])
            write(resultdir/'result.json',result);all_results.append(result);attempt_row['status']='PASS';print(json.dumps({'tag':tag,'status':'PASS','seconds':elapsed,'peak_allocated_gib':peak_alloc/2**30,'epochs':len(info['history'])}),flush=True);return result
        except torch.cuda.OutOfMemoryError as e:
            attempt_row['status']='OOM';write(resultdir/f'oom_attempt_{attempt}.json',{'error':repr(e),'traceback':traceback.format_exc()});model=None;gc.collect();torch.cuda.empty_cache()
            if attempt==2:break
        except Exception as e:
            attempt_row['status']='FAIL';write(resultdir/f'failure_attempt_{attempt}.json',{'error':repr(e),'traceback':traceback.format_exc()});print(json.dumps({'tag':tag,'status':'FAIL','error':repr(e)}),flush=True);model=None;gc.collect();torch.cuda.empty_cache();break
    failed={'tag':tag,'case':cfg['case'],'uid':cfg['uid'],'method':cfg['method'],'status':'FAIL','source_train_count':cfg['source_train_count'],'source_validation_count':cfg['source_validation_count'],'test_train_count':len(ids),'test_validation_count':len(va),'outputs':len(labels),'final_refit':final_ids is not None}
    all_results.append(failed);return failed
for cfg in configs:execute(cfg,2e-5,cfg['case'])
selected={}
for case in ['api_cv_multi','category_cv']:
    cfg=next(c for c in configs if c['case']==case)
    if not next(r for r in all_results if r['tag']==case)['status']=='PASS':continue
    extra=execute(cfg,3e-5,case+'_lr3e5')
    if extra['status']!='PASS':continue
    rs=[r for r in all_results if r['tag'] in [case,case+'_lr3e5']]
    scores=[{'ratio':cfg['ratio'],'learning_rate':r['learning_rate'],'fold_id':cfg['fold_id'],'best_epoch':r['training']['best_epoch'],**r['training']['best_metrics']} for r in rs]
    choice=tr.choose_config(scores,[cfg['fold_id']],loaded[case][0]['task']);selected[case]={'chosen':choice,'scope':'one saved Fold, bounded subset, API ratio1 only; NOT production hyperparameter selection','actual_gpu_scores':scores};write(P/'configs'/(case+'_bounded_selection.json'),selected[case])
if 'category_cv' in selected:
    cfg=next(c for c in configs if c['case']=='category_cv');ids=loaded['category_cv'][1][0]['final_training']['train_entity_ids'];choice=selected['category_cv']['chosen']
    execute(cfg,choice['learning_rate'],'category_cv_final',final_ids=ids,epochs=min(2,choice['epochs']))
write(P/'logs/training_summary.json',{'results':all_results,'attempts':attempts,'bounded_selections':selected,'planned_calls':9,'actual_calls':len(attempts),'production_training_started':False,'fixed_evaluation_used':False,'all_primary_passed':all(next(r for r in all_results if r['tag']==c['case'])['status']=='PASS' for c in configs)})
print('FINISHED',json.dumps({'primary_pass':sum(r['status']=='PASS' for r in all_results[:6]),'calls':len(attempts),'model_results':len(all_results)}),flush=True)
