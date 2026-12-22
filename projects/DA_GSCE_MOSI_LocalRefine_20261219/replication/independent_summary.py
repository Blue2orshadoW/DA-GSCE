"""Independent NumPy-only six-run scope follow-up audit and descriptive summary.

Writes only INDEPENDENT_* beside this file. Never imports training code/Torch,
changes a frozen file, spawns a process, selects a model, or accesses TEST.
"""
from pathlib import Path
import csv,datetime,gzip,hashlib,json,math,os,sys
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
SEEDS=(2026,2027,2028)
ARMS=('lower_head','last12_blocks')
METRICS=('MAE','Corr','Non0_Acc2','Non0_F1','Acc7')
COMP_METRIC=dict(MAE='MAE',Corr='Corr',Non0_Acc2='Non0_Acc2',Non0_F1='Non0_F1',Acc7='Acc7')
FIXED=('epochs','patience','batch_size','eval_batch_size','accumulation','cpu_threads','lr','bert_lr','weight_decay','dropout','decay_policy','scheduler','warmup_ratio','end_lr_factor','use_ema','ema_decay')

def need(value,message):
    if not value:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def contained(path,parent):
    path=Path(path).resolve();parent=Path(parent).resolve()
    need(path==parent or parent in path.parents,'Path outside declared root: '+str(path))
    return path

def output(name,text):
    need(name.startswith('INDEPENDENT_')and Path(name).name==name,'Only INDEPENDENT_* outputs allowed')
    p=BASE/name;t=p.with_name(p.name+'.tmp');t.write_text(text,encoding='utf-8');os.replace(str(t),str(p))

def dump(name,obj):output(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(name,keys,rows):
    import io
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=keys);w.writeheader();w.writerows({k:r.get(k,'')for k in keys}for r in rows);output(name,'\ufeff'+s.getvalue())

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))

def score(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    need(y.ndim==p.ndim==1 and y.shape==p.shape and y.size>1 and bool(np.isfinite(y).all())and bool(np.isfinite(p).all()),'Invalid scoring arrays')
    need(float(np.ptp(y))>0 and float(np.ptp(p))>0,'Undefined constant correlation')
    mask=y!=0.;truth=y[mask]>0.;guess=p[mask]>0.;need(bool(mask.any()),'No nonzero targets')
    weighted=0.
    for label in (False,True):
        t=int(np.count_nonzero(truth==label));q=int(np.count_nonzero(guess==label));tp=int(np.count_nonzero((truth==label)&(guess==label)));weighted+=t*(2.*tp/(t+q)if t+q else 0.)
    return dict(N=int(len(y)),Non0_N=int(mask.sum()),MAE=float(np.abs(p-y).mean()),Corr=float(np.corrcoef(y,p)[0,1]),Non0_Acc2=float((truth==guess).mean()),Non0_F1=float(weighted/mask.sum()),Acc7=float((np.rint(np.clip(y,-3,3))==np.rint(np.clip(p,-3,3))).mean()))

def known_metric_check():
    m=score([-2.,-1.,0.,1.,2.],[-1.,1.,0.,1.,2.]);need(abs(m['MAE']-.6)<1e-15 and abs(m['Non0_Acc2']-.75)<1e-15 and abs(m['Non0_F1']-(11./15.))<1e-15 and abs(m['Acc7']-.6)<1e-15,'Independent hand-computed metric check failed')


def folder_for(arm,seed):
    if seed==2026:return ROOT/('stage1'if arm=='lower_head'else'stage4')/'runs'/(arm+'_seed2026')
    return BASE/'runs'/('%s_seed%d'%(arm,seed))


def audit(arm,seed):
    folder=folder_for(arm,seed);comp=read(folder/'COMPLETE.json');cfg=read(folder/'config.json');history=read(folder/'history.json');order=read(folder/'train_order_SHA_by_epoch.json')
    tag='%s seed%d: '%(arm,seed)
    need(comp.get('status')=='completed'and comp.get('smoke')is False and comp.get('TEST_used')is False and cfg.get('TEST_used')is False,tag+'not a complete full TRAIN/VALID run')
    for obj in (comp,cfg):need(obj.get('seed')==seed and obj.get('preset')==arm and obj.get('dataset')=='MOSI'and obj.get('arm')=='all_sources',tag+'run identity mismatch')
    need(cfg['TRAIN_N']==1284 and cfg['VALID_N']==229 and comp['VALID']['N']==229 and comp['TRAIN_selected_in_sample']['N']==1284,tag+'split counts mismatch')
    need(cfg['epochs']==32 and cfg['patience']==6 and cfg['use_ema']is False and comp['selected_weight_state']=='raw',tag+'recipe/weight-state mismatch')
    need(comp['parameters']==cfg['parameters']and comp['initial_state_SHA256']==cfg['initial_state_SHA256'],tag+'parameter/init mismatch')
    need(comp['code_SHA256']==cfg['code_SHA256'],tag+'COMPLETE/config code identity mismatch')
    package=ROOT/('stage1'if arm=='lower_head'else'stage4')/'package'
    for rel,h in cfg['code_SHA256'].items():need(sha(contained(package/rel,package))==h,tag+'executed code drift '+rel)
    need(cfg['original_code_SHA256']==read(package/'configs/original_code_SHA256.json'),tag+'inherited origin receipt mismatch')
    source_lock={str(Path(item['path']).resolve()).casefold():item['SHA256']for item in read(BASE/'SOURCE_SNAPSHOT_SHA256.json')['files']}
    adapter=read(ROOT.parent/'DA_GSCE_五指标与基线目标_20261218/local_probe/LOCAL_ADAPTER_MANIFEST.json');registered_adapter_differences=[]
    compatibility_receipt=ROOT/'analysis/ROOT_FROZEN_SCOPE_EVIDENCE.json';patches=read(compatibility_receipt)['common_local_compatibility_patches']
    if isinstance(patches,dict):patches=[patches]
    need(len(patches)==1 and patches[0]['path']=='code/checkpoint_io.py',tag+'expected sole explicit local checkpoint compatibility patch')
    allowed_patch=patches[0]
    for rel,h in cfg['original_code_SHA256'].items():
        actual=contained(package/'original'/rel,package/'original');current=sha(actual)
        need(source_lock.get(str(actual).casefold())==current,tag+'locked local original-source drift '+rel)
        if current!=h:
            need(rel=='code/checkpoint_io.py' and rel==allowed_patch['path'] and h==allowed_patch['legacy_cloud_SHA256'] and current==allowed_patch['common_local_Torch28_SHA256'],tag+'source difference is not the sole root-receipted compatibility patch '+rel)
            adapter_rel='original/'+rel
            need(adapter['source_SHA256'].get(adapter_rel)==h and adapter['local_changed_SHA256'].get(adapter_rel)==current,tag+'unregistered source adaptation '+rel)
            registered_adapter_differences.append(dict(file=rel,inherited_origin_SHA256=h,recorded_local_adapter_SHA256=current))
    need(sha(contained(cfg['plan'],ROOT))==cfg['plan_SHA256']==comp['plan_SHA256'],tag+'executed plan SHA mismatch')
    for rel,h in comp['artifacts_SHA256'].items():need(sha(contained(folder/rel.replace('\\','/'),folder))==h,tag+'retained artifact SHA mismatch '+rel)
    need(sha(folder/'best.pt')==comp['checkpoint_SHA256'],tag+'selected checkpoint SHA mismatch')
    n=comp['epochs_trained'];selected=comp['selected_epoch'];need(1<=selected<=n<=32 and len(history)==n and comp['optimizer_steps']==41*n,tag+'epoch/step mismatch')
    need([h['epoch']for h in history]==list(range(1,n+1))and set(order)=={str(i)for i in range(1,n+1)},tag+'history/order coverage mismatch')
    best=math.inf;left=6;chosen_epoch=None
    for h in history:
        need(h['VALID']['N']==229 and h['VALID']['Non0_N']==216 and h['selection_weight_state']=='raw',tag+'epoch scoring scope mismatch')
        choose=h['VALID']['MAE']<best-1e-6;need(bool(h['selected'])==choose,tag+'selection rule mismatch')
        if choose:best=h['VALID']['MAE'];chosen_epoch=h['epoch'];left=6
        else:left-=1
        need(h['optimizer_steps_total']==41*h['epoch'],tag+'per-epoch step mismatch')
    need(chosen_epoch==selected and (n==32 or left==0),tag+'checkpoint/early-stop mismatch')
    need(comp['selected_reload_MAE_gap']<=1e-6 and comp['selected_reload_prediction_max_gap']<=1e-6,tag+'recorded reload mismatch')
    predictions=rows(folder/'valid_predictions.csv');need(len(predictions)==229 and len({r['id']for r in predictions})==229,tag+'expected229unique IDs')
    y=np.asarray([float(r['y'])for r in predictions]);p=np.asarray([float(r['prediction'])for r in predictions]);metrics=score(y,p)
    need(metrics['Non0_N']==216,tag+'nonzero count mismatch')
    for k in METRICS:
        key=COMP_METRIC[k];need(abs(metrics[k]-comp['VALID'][key])<=1e-12 and abs(metrics[k]-history[selected-1]['VALID'][key])<=1e-12,tag+'independent metric mismatch '+k)
    for i,r in enumerate(predictions):need(r['source_id']==r['id'].split('$_$')[0]and abs(float(r['absolute_error'])-abs(p[i]-y[i]))<=1e-12,tag+'per-example identity/error mismatch')
    with gzip.open(folder/'epochs'/('valid_epoch_%03d.csv.gz'%selected),'rt',encoding='utf-8',newline='')as f:epoch_rows=list(csv.DictReader(f))
    need([(r['id'],float(r['y']))for r in epoch_rows]==[(r['id'],float(r['y']))for r in predictions],tag+'selected epoch prediction identity mismatch')
    replay=max(abs(float(a['prediction'])-float(b['prediction']))for a,b in zip(epoch_rows,predictions));need(replay<=1e-6,tag+'selected epoch replay mismatch')
    sample=rows(folder/'sample_order.csv');need(sum(r['split']=='train'for r in sample)==1284 and sum(r['split']=='valid'for r in sample)==229,tag+'sample order coverage mismatch')
    need([(r['id'])for r in sample if r['split']=='valid']==[r['id']for r in predictions],tag+'prediction order differs from recorded VALID order')
    if arm=='last12_blocks':need(cfg['training_scope']['trainable_encoder_blocks']==12 and cfg['training_scope']['embeddings_frozen_eval']is True and cfg['training_scope']['pooler_frozen_eval']is True,tag+'candidate scope metadata mismatch')
    canonical=ROOT/'stage1/runs/lower_head_seed2026/sample_order.csv';need(sha(folder/'sample_order.csv')==sha(canonical),tag+'canonical TRAIN/VALID sample order mismatch')
    ref=read(ROOT/('stage1/runs/lower_head_seed2026/config.json'if arm=='lower_head'else'stage4/runs/last12_blocks_seed2026/config.json'))
    for key in FIXED:need(cfg[key]==ref[key],tag+'fixed recipe differs '+key)
    need(cfg['parameters']==ref['parameters'],tag+'scope-specific parameter count differs across seeds')
    independent_hashes={name:sha(folder/name)for name in ('COMPLETE.json','config.json','history.json','train_order_SHA_by_epoch.json','sample_order.csv','valid_predictions.csv','best.pt')}
    rec=dict(preset=arm,seed=seed,source='existing_seed2026_reference'if seed==2026 else'fresh_followup',folder=str(folder),selected_epoch=selected,epochs_trained=n,TRAIN_N=1284,VALID_unique_N=229,Non0_N=216,metrics={k:metrics[k]for k in METRICS},parameters=cfg['parameters'],initial_state_SHA256=cfg['initial_state_SHA256'],independent_SHA256=independent_hashes,artifacts_SHA_verified=len(comp['artifacts_SHA256']),executed_code_SHA_verified=True,pinned_local_original_source_SHA_verified=True,inherited_origin_receipt_verified=True,registered_local_adapter_differences=registered_adapter_differences,plan_SHA_verified=True,selection_rule_independently_verified=True,selected_epoch_prediction_replay_max_gap=replay)
    return rec,dict(cfg=cfg,order=order,rows=predictions,y=y,p=p,error=np.abs(p-y))


def pair(control,candidate,cd,dd):
    need(control['seed']==candidate['seed'],'Paired seed identity mismatch')
    need(control['initial_state_SHA256']==candidate['initial_state_SHA256'],'Paired original initialization mismatch')
    need(control['parameters']['registered']==candidate['parameters']['registered'],'Paired registered parameter count mismatch')
    need(candidate['parameters']['trainable']>control['parameters']['trainable'],'Expected genuine12-block trainable increase missing')
    a,b=cd['cfg'],dd['cfg']
    for key in FIXED+('cache_manifest_SHA256','BERT_files_SHA256','input_mask_T_A_V_GA_GV','actual_head'):
        need(a[key]==b[key],'Paired recipe/input differs '+key)
    overlap=min(len(cd['order']),len(dd['order']));need(all(cd['order'][str(i)]==dd['order'][str(i)]for i in range(1,overlap+1)),'Paired epoch TRAIN shuffle prefix mismatch')
    need([(r['id'],float(r['y']))for r in cd['rows']]==[(r['id'],float(r['y']))for r in dd['rows']],'Paired prediction IDs/labels mismatch')
    gains={k:(control['metrics'][k]-candidate['metrics'][k]if k=='MAE'else candidate['metrics'][k]-control['metrics'][k])for k in METRICS}
    return dict(seed=control['seed'],gains_positive_is_better=gains,same_initialization=True,same_registered_parameters=True,same_example_order_and_labels=True,same_recipe_and_inputs=True,common_epoch_TRAIN_order_verified=overlap,control_trainable=control['parameters']['trainable'],candidate_trainable=candidate['parameters']['trainable'],both_regression_gains_positive=gains['MAE']>0 and gains['Corr']>0)


def main():
    known_metric_check()
    snapshot=BASE/'SOURCE_SNAPSHOT_SHA256.json';auth=read(BASE/'AUTHORIZED_REPLICATION.json')
    need(auth['source_snapshot_SHA256']==sha(snapshot),'Authorized frozen source snapshot binding differs')
    frozen_files=read(snapshot)['files']
    for item in frozen_files:need(sha(item['path'])==item['SHA256'],'Frozen local source/resource drift '+item['path'])
    records=[];details={};pending=[]
    for seed in SEEDS:
        for arm in ARMS:
            folder=folder_for(arm,seed)
            if not(folder/'COMPLETE.json').is_file():pending.append(dict(seed=seed,preset=arm,path=str(folder),status='failed_preserved'if(folder/'FAILED.json').is_file()else'not_complete'));continue
            rec,data=audit(arm,seed);records.append(rec);details[(seed,arm)]=data
    canonical=None
    for rec in records:
        signature=[(r['id'],float(r['y']),r['source_id'])for r in details[(rec['seed'],rec['preset'])]['rows']]
        if canonical is None:canonical=signature
        else:need(canonical==signature,'Across-run VALID identities/labels/order mismatch')
    pairs=[];video_rows=[];paired_example_rows=[]
    for seed in SEEDS:
        selected={r['preset']:r for r in records if r['seed']==seed}
        if len(selected)!=2:continue
        cd,dd=details[(seed,ARMS[0])],details[(seed,ARMS[1])];pr=pair(selected[ARMS[0]],selected[ARMS[1]],cd,dd);pairs.append(pr)
        sources=np.asarray([r['source_id']for r in cd['rows']]);videos=sorted(set(sources));need(len(videos)==10,'Expected10 original VALID videos')
        delta=cd['error']-dd['error']
        for video in videos:
            mask=sources==video;video_rows.append(dict(scope='single_seed',seed=seed,source_id=video,N=int(mask.sum()),MAE_gain=float(delta[mask].mean()),control_MAE=float(cd['error'][mask].mean()),candidate_MAE=float(dd['error'][mask].mean()),leave_this_video_out_MAE_gain=float(delta[~mask].mean())))
    complete=not pending and len(records)==6 and len(pairs)==3;groups=[];gain_group=None;video_summary=None
    if complete:
        need(len({r['initial_state_SHA256']for r in records})==3,'Expected3distinct seed initial states with matching arm pairs')
        for arm in ARMS:
            values=np.asarray([[next(r for r in records if r['seed']==seed and r['preset']==arm)['metrics'][k]for k in METRICS]for seed in SEEDS]);groups.append(dict(preset=arm,seeds=list(SEEDS),seed_count=3,VALID_unique_N=229,Non0_unique_N=216,aggregation='arithmetic mean of per-seed metrics; sampleSD ddof1 across3 seeds',mean={k:float(values[:,i].mean())for i,k in enumerate(METRICS)},sample_SD={k:float(values[:,i].std(ddof=1))for i,k in enumerate(METRICS)}))
        g=np.asarray([[p['gains_positive_is_better'][k]for k in METRICS]for p in pairs]);gain_group=dict(mean={k:float(g[:,i].mean())for i,k in enumerate(METRICS)},sample_SD={k:float(g[:,i].std(ddof=1))for i,k in enumerate(METRICS)},positive_seed_count={k:int((g[:,i]>0).sum())for i,k in enumerate(METRICS)},both_regression_positive_seed_count=sum(p['both_regression_gains_positive']for p in pairs))
        ce=np.stack([details[(seed,ARMS[0])]['error']for seed in SEEDS]);de=np.stack([details[(seed,ARMS[1])]['error']for seed in SEEDS]);delta=ce-de;average_gain=delta.mean(axis=0);control_mean=ce.mean(axis=0);candidate_mean=de.mean(axis=0)
        sources=np.asarray([r['source_id']for r in details[(SEEDS[0],ARMS[0])]['rows']]);videos=sorted(set(sources));vg=[];loo=[]
        for i,r in enumerate(details[(SEEDS[0],ARMS[0])]['rows']):
            row=dict(id=r['id'],source_id=r['source_id'],y=float(r['y']),seed_count=3,control_seed_mean_absolute_error=float(control_mean[i]),candidate_seed_mean_absolute_error=float(candidate_mean[i]),seed_mean_MAE_gain=float(average_gain[i]))
            row.update({'MAE_gain_seed%d'%seed:float(delta[j,i])for j,seed in enumerate(SEEDS)});paired_example_rows.append(row)
        for video in videos:
            mask=sources==video;v=float(average_gain[mask].mean());l=float(average_gain[~mask].mean());vg.append(v);loo.append(l);video_rows.append(dict(scope='three_seed_mean_absolute_error',seed='2026|2027|2028',source_id=video,N=int(mask.sum()),MAE_gain=v,control_MAE=float(control_mean[mask].mean()),candidate_MAE=float(candidate_mean[mask].mean()),leave_this_video_out_MAE_gain=l))
        need(abs(float(average_gain.mean())-gain_group['mean']['MAE'])<1e-12,'Example/seed-average MAE gain mismatch')
        video_summary=dict(unique_videos=10,unique_examples=229,paired_seeds=3,aggregation='first average paired absolute errors across seeds for each fixed example, then aggregate by video; no prediction ensembling',positive_video_count=sum(v>0 for v in vg),negative_video_count=sum(v<0 for v in vg),sample_weighted_MAE_gain=float(average_gain.mean()),video_balanced_MAE_gain=float(np.mean(vg)),minimum_leave_one_video_out_MAE_gain=min(loo),maximum_leave_one_video_out_MAE_gain=max(loo),all_leave_one_video_out_gains_positive=min(loo)>0,descriptive_only=True)
    status='complete_three_seed_descriptive_followup'if complete else'partial_no_final_mean_or_claim'
    report=dict(status=status,created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),rationale='exploratory_secondary_two_regression_followup',original_primary_gate_passed=False,primary_gate_unchanged=True,postscreen_followup=True,independent_holdout=False,TEST_used=False,GPU_or_Torch_imported=False,runtime=dict(python=sys.executable,numpy=np.__version__),independent_script_SHA256=sha(Path(__file__)),sole_local_compatibility_patch_receipt_SHA256=sha(ROOT/'analysis/ROOT_FROZEN_SCOPE_EVIDENCE.json'),authorized_source_snapshot_SHA256=sha(snapshot),frozen_local_source_resource_files_verified=len(frozen_files),expected_records=6,verified_records=len(records),expected_paired_seeds=3,verified_paired_seeds=len(pairs),VALID_unique_N=229,Non0_unique_N=216,observations_not_independent_687=True,aggregation='mean(metrics computed separately per seed), sampleSD across3seeds; never score averaged predictions',records=records,paired_seed_differences=pairs,three_seed_groups=groups,three_seed_paired_gain_summary=gain_group,seed_mean_paired_video_summary=video_summary,pending=pending,limitations=['Exploratory secondary follow-up after screening; original primary gate remains failed and unchanged.','Same repeatedly used VALID229; no fresh holdout and no TEST.','Three paired training seeds, not687 independent validation observations.','Means and sampleSD are descriptive across seeds; mixed seed directions are reported without requiring every seed to win.','No ensemble, metric-wise checkpoint selection, posthoc calibration or model retraining.'])
    dump('INDEPENDENT_SUMMARY.json',report)
    perf=[]
    for r in records:perf.append(dict(level='single_seed',preset=r['preset'],seed=r['seed'],seed_count=1,VALID_unique_N=229,Non0_unique_N=216,selected_epoch=r['selected_epoch'],epochs_trained=r['epochs_trained'],**r['metrics']))
    for group in groups:perf.append(dict(level='three_seed_mean',preset=group['preset'],seed='2026|2027|2028',seed_count=3,VALID_unique_N=229,Non0_unique_N=216,**group['mean'],**{k+'_sample_SD':group['sample_SD'][k]for k in METRICS}))
    table('INDEPENDENT_PERFORMANCE.csv',['level','preset','seed','seed_count','VALID_unique_N','Non0_unique_N','selected_epoch','epochs_trained',*METRICS,*[k+'_sample_SD'for k in METRICS]],perf)
    table('INDEPENDENT_PAIRED_SEED_GAINS.csv',['seed',*METRICS,'both_regression_gains_positive'],[dict(seed=p['seed'],**p['gains_positive_is_better'],both_regression_gains_positive=p['both_regression_gains_positive'])for p in pairs])
    table('INDEPENDENT_VIDEO_GAINS.csv',['scope','seed','source_id','N','control_MAE','candidate_MAE','MAE_gain','leave_this_video_out_MAE_gain'],video_rows)
    table('INDEPENDENT_PAIRED_EXAMPLE_ERRORS.csv',['id','source_id','y','seed_count','control_seed_mean_absolute_error','candidate_seed_mean_absolute_error','seed_mean_MAE_gain',*['MAE_gain_seed%d'%seed for seed in SEEDS]],paired_example_rows)
    lines=['MOSI matched last4 versus encoder12 exploratory follow-up','',status+'; verified '+str(len(records))+'/6 records and '+str(len(pairs))+'/3 paired seeds.','', '原primary gate仍失败且不改；本次为exploratory_secondary_two_regression_followup。VALID独立ID229（Non0分类216），同一组ID在3seed重复评估；不把687当独立样本。','','| arm | seed | selected/trained | MAE↓ | Corr↑ | Non0 Acc2↑ | weighted F1↑ | Acc7↑ |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:lines.append('| '+r['preset']+' | '+str(r['seed'])+' | '+str(r['selected_epoch'])+'/'+str(r['epochs_trained'])+' | '+' | '.join('%.6f'%r['metrics'][k]for k in METRICS)+' |')
    if complete:
        lines+=['','各seed分别算指标后取算术均值±sample SD（ddof1），未对预测做ensemble：','','| arm | seeds | MAE↓ | Corr↑ | Non0 Acc2↑ | weighted F1↑ | Acc7↑ |','|---|---:|---:|---:|---:|---:|---:|']
        for gr in groups:lines.append('| '+gr['preset']+' | 3 | '+' | '.join('%.6f ± %.6f'%(gr['mean'][k],gr['sample_SD'][k])for k in METRICS)+' |')
        lines+=['','last12相对匹配lower_head的逐seed改善（正数为优）：','','| seed | MAE gain | Corr gain | Non0 Acc2 gain | weighted F1 gain | Acc7 gain |','|---|---:|---:|---:|---:|---:|']
        for pr in pairs:lines.append('| '+str(pr['seed'])+' | '+' | '.join('%+.6f'%pr['gains_positive_is_better'][k]for k in METRICS)+' |')
        lines+=['','三seed平均改善：'+'; '.join(k+'=%+.6f'%gain_group['mean'][k]for k in METRICS)+'。','两项回归均改善的seed数：'+str(gain_group['both_regression_positive_seed_count'])+'/3；各指标改善seed数：'+str(gain_group['positive_seed_count'])+'。','逐例先平均3seed绝对误差后，视频MAE改善'+str(video_summary['positive_video_count'])+'/10；留一视频最小MAE改善%.6f。'%video_summary['minimum_leave_one_video_out_MAE_gain']]
    else:lines+=['','尚有真实运行未完成，暂不生成最终三seed均值、SD或seed平均逐例结论。']
    lines+=['','初始化、样本/标签、共同轮次TRAIN顺序、固定recipe/input、registered参数规模配对；允许且明确记录last4与last12的trainable参数数目不同。','每例CSV独立NumPy重算完整五指标；选中轮、每轮选择规则、文件/计划/执行代码/原source/checkpoint SHA均核验。','来源receipt保留旧cloud SHA；唯一允许的本地兼容差异为已由root明确登记且所有组相同的checkpoint_io weights_only=False补丁，其当前SHA另外由授权源锁校验；其余原source逐字节匹配旧pin。','这仍是重复使用VALID的postscreen描述性跟进，无TEST、无独立泛化或原primary gate成功结论。','']
    output('INDEPENDENT_READOUT.md','\n'.join(lines))
    if (BASE/'INDEPENDENT_FAILURE.json').exists():
        old_failure=read(BASE/'INDEPENDENT_FAILURE.json')
        dump('INDEPENDENT_FAILURE.json',dict(status='resolved_by_subsequent_successful_audit',previous_error=old_failure.get('error',old_failure.get('previous_error')),correction='Historical original_code_SHA256 is verified as origin metadata; actual pinned local files are checked against authorized frozen snapshot plus the explicitly registered local compatibility adapter.',latest_summary_status=status))
    print(json.dumps(dict(status=status,verified_records=len(records),verified_pairs=len(pairs),pending=pending,three_seed_groups=groups,three_seed_paired_gain_summary=gain_group),ensure_ascii=True))
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        dump('INDEPENDENT_FAILURE.json',dict(status='independent_audit_failed',error=repr(e),created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_gate_unchanged=True,TEST_used=False))
        raise
