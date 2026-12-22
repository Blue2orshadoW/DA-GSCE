"""Summarize every registered TRAIN/VALID run; no seed or TEST selection."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, statistics, time
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DATASETS = ('CH_SIMS', 'CH_SIMSV2', 'MOSI')
ARMS = ('all_sources', 'without_T', 'without_A_and_GA', 'without_V_and_GV')
EXPECTED_N = {'CH_SIMS': 456, 'CH_SIMSV2': 647, 'MOSI': 229}
METRICS = ('MAE', 'Corr', 'Acc3')
REQUIRED_FILES = ('COMPLETE.json', 'best.pt', 'metrics.jsonl', 'valid_predictions.csv', 'initial_state.json', 'config.json', 'sample_order.csv')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(str(tmp), str(path))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='raise')
        w.writeheader()
        w.writerows(rows)


def metric_values(dataset, y, prediction):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    if len(y) == 0 or y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Empty, nonfinite or shape-mismatched predictions')
    corr = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else None
    if dataset == 'MOSI':
        cy = np.rint(np.clip(y, -1, 1))
        cp = np.rint(np.clip(p, -1, 1))
    else:
        cy = np.searchsorted([-.1, .1], y, side='left')
        cp = np.searchsorted([-.1, .1], p, side='left')
    return dict(N=len(y), MAE=float(np.abs(y - p).mean()), Corr=corr, Acc3=float((cy == cp).mean()))


def registered_jobs(outputs, registration=None):
    outputs = Path(outputs).resolve()
    candidates = [Path(registration)] if registration else [outputs / 'REGISTRATION.json', outputs / 'registration.json', outputs / 'MATRIX_REGISTRATION.json']
    found = next((p for p in candidates if p.is_file()), None)
    if found:
        obj = read_json(found)
        jobs = obj.get('jobs')
        if not isinstance(jobs, list) or not jobs:
            raise ValueError('Registration must contain a nonempty jobs list: ' + str(found))
    else:
        jobs = [dict(dataset=d, arm=a, seed=s, job_id=d+'__'+a+'__seed'+str(s), out=str(outputs/'runs'/d/a/('seed_'+str(s)))) for d in DATASETS for a in ARMS for s in (2026, 2027, 2028)]
    result = []
    identities = set()
    for original in jobs:
        j = dict(original)
        for field in ('dataset', 'arm', 'seed', 'job_id'):
            if field not in j:
                raise ValueError('Missing registration field ' + field)
        j['seed'] = int(j['seed'])
        identity = (j['dataset'], j['arm'], j['seed'])
        if identity in identities or j['dataset'] not in DATASETS or j['arm'] not in ARMS:
            raise ValueError('Duplicate or unsupported registered run: ' + str(identity))
        identities.add(identity)
        p = Path(j.get('out', str(outputs/'runs'/j['dataset']/j['arm']/('seed_'+str(j['seed'])))))
        j['out'] = str((p if p.is_absolute() else outputs/p).resolve())
        result.append(j)
    # Any dataset/seed represented in a registration must include all four paired arms.
    for dataset, seed in sorted({(j['dataset'], j['seed']) for j in result}):
        if {j['arm'] for j in result if j['dataset']==dataset and j['seed']==seed} != set(ARMS):
            raise ValueError('Registration is not a complete four-arm pair for '+dataset+' seed '+str(seed))
    return result, found


def epoch_rows(path, job):
    rows = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception as ex:
                raise ValueError('Invalid metrics JSONL line '+str(line_no)+': '+str(ex))
            v = e.get('VALID', e.get('valid'))
            if 'epoch' not in e or not isinstance(v, dict):
                continue
            rows.append(dict(dataset=job['dataset'], arm=job['arm'], seed=job['seed'], job_id=job['job_id'], epoch=int(e['epoch']), train_MAE=e.get('train_MAE', e.get('TRAIN_MAE', e.get('train_loss'))), VALID_MAE=v.get('MAE'), VALID_Corr=v.get('Corr'), VALID_Acc3=v.get('Acc3'), selected=e.get('selected', False), epoch_seconds=e.get('epoch_seconds'), elapsed_seconds=e.get('elapsed_seconds')))
    return rows


def inspect_job(job, verify_checkpoint=True):
    folder = Path(job['out'])
    errors = []
    missing = [name for name in REQUIRED_FILES if not (folder/name).is_file()]
    if missing:
        errors.append('Missing artifacts: '+', '.join(missing))
        return dict(job=job, status='missing_or_failed', errors=errors), None, [], []
    try:
        c = read_json(folder/'COMPLETE.json')
        conf = read_json(folder/'config.json')
        init = read_json(folder/'initial_state.json')
        if c.get('status') != 'completed':
            errors.append('COMPLETE status is not completed')
        if c.get('smoke') is True or conf.get('smoke') is True or c.get('limited_run') is True:
            errors.append('Smoke/limited run cannot count as a formal complete run')
        if c.get('TEST_used') is True or conf.get('TEST_used') is True:
            errors.append('Unexpected TEST use')
        for key in ('dataset', 'arm', 'seed'):
            actual = c.get(key)
            if actual is not None and str(actual) != str(job[key]):
                errors.append('Marker identity mismatch: '+key)
        if c.get('job_id') is not None and c['job_id'] != job['job_id']:
            errors.append('Marker job_id mismatch')
        pred = read_csv(folder/'valid_predictions.csv')
        required = {'id', 'source_id', 'y', 'prediction', 'absolute_error'}
        if not pred or not required.issubset(pred[0]):
            raise ValueError('VALID CSV must contain id/source_id/y/prediction/absolute_error')
        if len({r['id'] for r in pred}) != len(pred):
            raise ValueError('Duplicate VALID IDs')
        if any(not r['source_id'] for r in pred):
            raise ValueError('Empty source_id')
        y = np.asarray([float(r['y']) for r in pred], dtype=np.float64)
        p = np.asarray([float(r['prediction']) for r in pred], dtype=np.float64)
        ae = np.asarray([float(r['absolute_error']) for r in pred], dtype=np.float64)
        recomputed = metric_values(job['dataset'], y, p)
        if len(pred) != EXPECTED_N[job['dataset']]:
            errors.append('Not full VALID: N='+str(len(pred))+' expected '+str(EXPECTED_N[job['dataset']]))
        if not np.isfinite(ae).all() or np.max(np.abs(ae-np.abs(y-p))) > 1e-6:
            errors.append('absolute_error CSV differs from |prediction-y|')
        if not isinstance(c.get('VALID'), dict):
            raise ValueError('Missing COMPLETE VALID metrics')
        for key in ('N', 'MAE', 'Corr', 'Acc3'):
            actual, saved = recomputed[key], c['VALID'].get(key)
            if actual is None and saved is None:
                continue
            if actual is None or saved is None or abs(float(actual)-float(saved)) > 1e-6:
                errors.append('Saved metric differs from predictions: '+key)
        epochs = epoch_rows(folder/'metrics.jsonl', job)
        if not epochs:
            errors.append('No full-epoch validation histories')
        elif len({r['epoch'] for r in epochs})!=len(epochs):
            errors.append('Duplicate epoch histories; failed runs must be preserved and restarted in a clean directory')
        for epoch in epochs:
            fp=folder/'epochs'/('valid_epoch_%03d.csv.gz' % epoch['epoch'])
            if not fp.is_file():errors.append('Missing per-epoch predictions: '+fp.name)
        if c.get('selected_epoch') not in [r['epoch'] for r in epochs]:
            errors.append('selected_epoch absent from epoch histories')
        initial_sha = c.get('initial_state_SHA256') or init.get('initial_state_SHA256')
        if not initial_sha:
            errors.append('Missing initial_state_SHA256')
        if init.get('initial_state_SHA256') and initial_sha != init.get('initial_state_SHA256'):
            errors.append('Initial SHA differs between marker and initial_state.json')
        checkpoint_sha = c.get('checkpoint_SHA256')
        if not checkpoint_sha:
            errors.append('Missing checkpoint_SHA256')
        elif verify_checkpoint and sha256(folder/'best.pt') != checkpoint_sha:
            errors.append('Checkpoint SHA differs from completed marker')
        if (folder/'sample_order.csv').stat().st_size == 0:
            errors.append('Empty sample_order.csv')
        if not (folder/'valid_representations.npz').is_file():
            errors.append('Missing selected VALID representations')
        else:
            with np.load(str(folder/'valid_representations.npz'),allow_pickle=False) as z:
                if list(z['ids'].astype(str)) != [r['id'] for r in pred] or z['z320'].shape != (len(pred),320) or z['hidden77'].shape != (len(pred),77):
                    errors.append('Selected representation IDs/shapes differ')
                elif not np.isfinite(z['z320']).all() or not np.isfinite(z['hidden77']).all():
                    errors.append('Nonfinite selected representation')
        contract_fields=('dataset','cache_manifest_SHA256','BERT_files_SHA256','original_code_SHA256','actual_head','selection','precision','TRAIN_N','VALID_N','epochs','patience','lr','bert_lr','weight_decay','batch_size','accumulation','eval_batch_size')
        contract={k:conf.get(k) for k in contract_fields}
        contract['core_training_code_SHA256']={k:v for k,v in conf.get('code_SHA256',{}).items() if k in ('code/train.py','code/common.py','code/modality_model.py','code/data_cache.py')}
        for required_contract in ('cache_manifest_SHA256','BERT_files_SHA256','original_code_SHA256','actual_head'):
            if not contract.get(required_contract):errors.append('Missing input/training contract field: '+required_contract)
        contract_sha=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
        params = c.get('parameters', {})
        if not params.get('registered') or params.get('trainable') is None:
            errors.append('Missing parameter counts')
        elif not 0 <= int(params['trainable']) <= int(params['registered']):
            errors.append('Invalid parameter counts')
        run = dict(job_id=job['job_id'], dataset=job['dataset'], arm=job['arm'], seed=job['seed'], N=recomputed['N'], MAE=recomputed['MAE'], Corr=recomputed['Corr'], Acc3=recomputed['Acc3'], selected_epoch=c.get('selected_epoch'), epochs_trained=c.get('epochs_trained'), registered_parameters=params.get('registered'), trainable_parameters=params.get('trainable'), initial_state_SHA256=initial_sha, checkpoint_SHA256=checkpoint_sha, seconds=c.get('seconds'), sample_order_SHA256=sha256(folder/'sample_order.csv'), input_contract_SHA256=contract_sha, TEST_used=False, scope='complete VALID; exploratory development')
        return dict(job=job, status='invalid' if errors else 'completed', errors=errors, full_VALID_N=len(pred)), run, pred, epochs
    except Exception as ex:
        errors.append(type(ex).__name__+': '+str(ex))
        return dict(job=job, status='invalid', errors=errors), None, [], []


def comparison_tables(summary_dir, aggregate):
    def fmt(row, metric):
        mean, sd = row.get(metric+'_mean'), row.get(metric+'_sample_SD')
        if mean is None:
            return '--'
        return '{:.6f}'.format(mean) + (' +/- {:.6f}'.format(sd) if sd is not None else '')
    lookup={(r['dataset'],r['arm']):r for r in aggregate}
    md=['# Five-slot source-bundle training ablations (VALID)', '', 'All registered seeds are retained. Each checkpoint is selected by complete VALID MAE. These are exploratory development results; they are not TEST results.', '', '| Dataset | Input variant | Seed count | MAE mean +/- SD | Corr mean +/- SD | Acc3 mean +/- SD |', '|---|---|---:|---:|---:|---:|']
    tex=[r'\begin{table}[!htbp]',r'\centering',r'\caption{Matched five-slot source-bundle training ablations on complete VALID. All paired seeds are retained. Bold denotes the lowest mean MAE within each dataset; underlining denotes the second distinct mean.}',r'\begin{tabular}{llccc}',r'\hline',r'Dataset & Input variant & MAE $\downarrow$ & Corr $\uparrow$ & Acc-3 $\uparrow$ \\',r'\hline']
    for ds in DATASETS:
        group=[lookup[(ds,a)] for a in ARMS if (ds,a) in lookup]
        eligible=[r for r in group if r['complete_seed_set']]
        mae_ranks=sorted({r['MAE_mean'] for r in eligible})
        for r in group:
            md.append('| {} | {} | {}/{} | {} | {} | {} |'.format(ds,r['arm'],r['seeds_N'],r['seeds_expected'],fmt(r,'MAE'),fmt(r,'Corr'),fmt(r,'Acc3')))
            cells=[]
            for metric in METRICS:
                value=fmt(r,metric).replace('+/-',r'$\pm$')
                if metric=='MAE' and r in eligible and mae_ranks:
                    if r['MAE_mean']==mae_ranks[0]:value=r'\textbf{'+value+'}'
                    elif len(mae_ranks)>1 and r['MAE_mean']==mae_ranks[1]:value=r'\underline{'+value+'}'
                cells.append(value)
            tex.append(ds.replace('_',r'\_')+' & '+r['arm'].replace('_',r'\_')+' & '+' & '.join(cells)+r' \\')
        tex.append(r'\hline')
    tex.extend([r'\end{tabular}',r'\end{table}'])
    (summary_dir/'ablation_table.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    (summary_dir/'ablation_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')


def plot_results(summary_dir, runs, histories, aggregate, predictions):
    result={'status':'pending','files':[],'reason':None}
    try:
        os.environ.setdefault('MPLCONFIGDIR',str(summary_dir/'.mpl_cache'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
        colors=['#2894CF','#9B72CE','#2EAC9E','#CA8068']
        seeds=sorted({int(r['seed']) for r in runs})
        fig,axes=plt.subplots(3,4,figsize=(14,9),squeeze=False)
        for di,ds in enumerate(DATASETS):
            for ai,arm in enumerate(ARMS):
                ax=axes[di,ai]
                for si,seed in enumerate(seeds):
                    rr=sorted([h for h in histories if h['dataset']==ds and h['arm']==arm and h['seed']==seed],key=lambda x:x['epoch'])
                    rr=[h for h in rr if h['VALID_MAE'] is not None]
                    if not rr:continue
                    ax.plot([h['epoch'] for h in rr],[h['VALID_MAE'] for h in rr],color=colors[si%len(colors)],label=str(seed),lw=1.2)
                    run=next((r for r in runs if r['dataset']==ds and r['arm']==arm and r['seed']==seed),None)
                    if run:
                        h=next((h for h in rr if h['epoch']==run['selected_epoch']),None)
                        if h:ax.plot(h['epoch'],h['VALID_MAE'],marker='o',ms=4,color=colors[si%len(colors)])
                ax.set_title(ds+' / '+arm.replace('without_','no ').replace('_',' '),fontsize=8)
                ax.set_xlabel('Epoch');ax.set_ylabel('VALID MAE');ax.grid(alpha=.15)
        handles,labels=axes[0,0].get_legend_handles_labels()
        if handles:fig.legend(handles,labels,loc='upper center',ncol=max(1,len(labels)))
        fig.suptitle('Complete VALID histories of completed runs; markers show selected checkpoints',y=.995,fontsize=12);fig.tight_layout(rect=[0,0,1,.95])
        for ext in ['pdf','svg','png']:
            target=summary_dir/('training_curves.'+ext);fig.savefig(str(target),dpi=200);result['files'].append(target.name)
        plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),squeeze=False)
        for di,ds in enumerate(DATASETS):
            ax=axes[0,di]
            for ai,arm in enumerate(ARMS):
                r=next((r for r in aggregate if r['dataset']==ds and r['arm']==arm),None)
                if r and r['MAE_mean'] is not None:
                    ax.errorbar(ai,r['MAE_mean'],yerr=r['MAE_sample_SD'] or 0,fmt='o',color=colors[ai],capsize=3)
                    for run in runs:
                        if run['dataset']==ds and run['arm']==arm:ax.scatter(ai,run['MAE'],s=12,facecolors='none',edgecolors=colors[ai])
            ax.set_title(ds);ax.set_xticks(range(4));ax.set_xticklabels(['All','No T','No A+GA','No V+GV'],rotation=20);ax.set_ylabel('VALID MAE');ax.grid(alpha=.15)
        fig.suptitle('Completed registered seed results, mean and sample SD');fig.tight_layout()
        for ext in ['pdf','svg','png']:
            target=summary_dir/('ablation_validation.'+ext);fig.savefig(str(target),dpi=200);result['files'].append(target.name)
        plt.close(fig)
        fig,axes=plt.subplots(3,4,figsize=(12,9),squeeze=False)
        for di,ds in enumerate(DATASETS):
            for ai,arm in enumerate(ARMS):
                ax=axes[di,ai]
                for si,seed in enumerate(seeds):
                    rows=predictions.get((ds,arm,seed),[])
                    if rows:ax.scatter([float(r['y']) for r in rows],[float(r['prediction']) for r in rows],s=3,alpha=.25,color=colors[si%len(colors)],rasterized=True)
                limit=3 if ds=='MOSI' else 1
                ax.plot([-limit,limit],[-limit,limit],'--',color='#626D79',lw=.8);ax.set_xlim(-limit,limit);ax.set_ylim(-limit,limit);ax.set_title(ds+' / '+arm.replace('_',' '),fontsize=8);ax.set_xlabel('Annotation');ax.set_ylabel('Prediction')
        fig.suptitle('Full VALID predictions of completed runs; no seed selection');fig.tight_layout(rect=[0,0,1,.96])
        for ext in ['pdf','svg','png']:
            target=summary_dir/('validation_prediction_scatter.'+ext);fig.savefig(str(target),dpi=200);result['files'].append(target.name)
        plt.close(fig)
        result['status']='completed'
    except Exception as ex:
        result['status']='plots_pending'
        result['reason']=type(ex).__name__+': '+str(ex)
        try:
            plt.close('all')
        except Exception:
            pass
    return result


def summarize(outputs, registration=None, verify_checkpoint=True, make_plots=True):
    outputs=Path(outputs).resolve();summary=outputs/'summary';summary.mkdir(parents=True,exist_ok=True)
    jobs, registration_path=registered_jobs(outputs,registration)
    audits=[];runs=[];histories=[];predictions={};run_map={}
    for job in jobs:
        audit,run,pred,epochs=inspect_job(job,verify_checkpoint)
        audits.append(audit)
        if audit['status']=='completed':
            runs.append(run);histories.extend(epochs);key=(job['dataset'],job['arm'],job['seed']);predictions[key]=pred;run_map[key]=run
    pair_errors=[];paired_seed=[];paired_sample=[]
    for ds,seed in sorted({(j['dataset'],j['seed']) for j in jobs}):
        base=run_map.get((ds,'all_sources',seed));bp=predictions.get((ds,'all_sources',seed))
        if not base:continue
        for arm in ARMS[1:]:
            run=run_map.get((ds,arm,seed));rp=predictions.get((ds,arm,seed))
            if not run:continue
            if [r['id'] for r in bp]!=[r['id'] for r in rp] or [r['source_id'] for r in bp]!=[r['source_id'] for r in rp] or [float(r['y']) for r in bp]!=[float(r['y']) for r in rp]:
                pair_errors.append(ds+' '+arm+' seed '+str(seed)+': paired IDs, source IDs or labels differ');continue
            if base['input_contract_SHA256']!=run['input_contract_SHA256']:
                pair_errors.append(ds+' '+arm+' seed '+str(seed)+': cache/BERT/training contract differs')
            if base['sample_order_SHA256']!=run['sample_order_SHA256']:
                pair_errors.append(ds+' '+arm+' seed '+str(seed)+': sample_order.csv differs')
            if base['registered_parameters']!=run['registered_parameters']:
                pair_errors.append(ds+' '+arm+' seed '+str(seed)+': registered parameter counts differ')
            if base['initial_state_SHA256']!=run['initial_state_SHA256']:
                pair_errors.append(ds+' '+arm+' seed '+str(seed)+': initial model SHA differs')
            paired_seed.append(dict(dataset=ds,arm=arm,seed=seed,N=run['N'],full_MAE=base['MAE'],variant_MAE=run['MAE'],delta_MAE_variant_minus_full=run['MAE']-base['MAE'],delta_Corr_variant_minus_full=(run['Corr']-base['Corr']) if run['Corr'] is not None and base['Corr'] is not None else None,delta_Acc3_variant_minus_full=run['Acc3']-base['Acc3'],full_has_lower_MAE=base['MAE']<run['MAE'],same_initial_state=base['initial_state_SHA256']==run['initial_state_SHA256']))
            for a,b in zip(bp,rp):
                paired_sample.append(dict(dataset=ds,arm=arm,seed=seed,id=a['id'],source_id=a['source_id'],y=float(a['y']),full_prediction=float(a['prediction']),variant_prediction=float(b['prediction']),full_absolute_error=float(a['absolute_error']),variant_absolute_error=float(b['absolute_error']),delta_absolute_error_variant_minus_full=float(b['absolute_error'])-float(a['absolute_error'])))
    aggregate=[]
    for ds,arm in sorted({(j['dataset'],j['arm']) for j in jobs}):
        expected=sorted(j['seed'] for j in jobs if j['dataset']==ds and j['arm']==arm)
        rr=sorted([r for r in runs if r['dataset']==ds and r['arm']==arm],key=lambda r:r['seed']);row=dict(dataset=ds,arm=arm,seeds_N=len(rr),seeds_expected=len(expected),seeds_present=' '.join(str(r['seed']) for r in rr),complete_seed_set=[r['seed'] for r in rr]==expected,N_per_seed=EXPECTED_N[ds])
        for metric in METRICS:
            values=[r[metric] for r in rr if r[metric] is not None];row[metric+'_defined_seeds_N']=len(values);row[metric+'_mean']=statistics.mean(values) if values and len(values)==len(rr) else None;row[metric+'_sample_SD']=statistics.stdev(values) if len(values)>1 and len(values)==len(rr) else None
        dd=[p['delta_MAE_variant_minus_full'] for p in paired_seed if p['dataset']==ds and p['arm']==arm]
        row['paired_delta_MAE_mean']=statistics.mean(dd) if dd else None;row['paired_delta_MAE_sample_SD']=statistics.stdev(dd) if len(dd)>1 else None;row['full_lower_MAE_seed_count']=sum(p['full_has_lower_MAE'] for p in paired_seed if p['dataset']==ds and p['arm']==arm) if arm!='all_sources' else None;aggregate.append(row)
    write_csv(summary/'per_run_metrics.csv',runs,['job_id','dataset','arm','seed','N','MAE','Corr','Acc3','selected_epoch','epochs_trained','registered_parameters','trainable_parameters','initial_state_SHA256','checkpoint_SHA256','seconds','sample_order_SHA256','input_contract_SHA256','TEST_used','scope'])
    write_csv(summary/'ablation_mean_sd.csv',aggregate,['dataset','arm','seeds_N','seeds_expected','seeds_present','complete_seed_set','N_per_seed','MAE_mean','MAE_sample_SD','Corr_mean','Corr_sample_SD','Acc3_mean','Acc3_sample_SD','MAE_defined_seeds_N','Corr_defined_seeds_N','Acc3_defined_seeds_N','paired_delta_MAE_mean','paired_delta_MAE_sample_SD','full_lower_MAE_seed_count'])
    write_csv(summary/'paired_seed_differences.csv',paired_seed,['dataset','arm','seed','N','full_MAE','variant_MAE','delta_MAE_variant_minus_full','delta_Corr_variant_minus_full','delta_Acc3_variant_minus_full','full_has_lower_MAE','same_initial_state'])
    write_csv(summary/'paired_sample_error_differences.csv',paired_sample,['dataset','arm','seed','id','source_id','y','full_prediction','variant_prediction','full_absolute_error','variant_absolute_error','delta_absolute_error_variant_minus_full'])
    write_csv(summary/'training_curves.csv',histories,['dataset','arm','seed','job_id','epoch','train_MAE','VALID_MAE','VALID_Corr','VALID_Acc3','selected','epoch_seconds','elapsed_seconds'])
    comparison_tables(summary,aggregate)
    plots=plot_results(summary,runs,histories,aggregate,predictions) if make_plots and runs else dict(status='plots_pending',files=[],reason='No complete runs yet' if not runs else 'Plotting disabled by --no-plots')
    write_json(summary/'PLOT_STATUS.json',plots)
    complete=len(runs)==len(jobs) and not pair_errors and all(a['status']=='completed' for a in audits)
    full_matrix = {(j['dataset'],j['arm'],j['seed']) for j in jobs} == {(d,a,s) for d in DATASETS for a in ARMS for s in (2026,2027,2028)}
    result=dict(status='completed' if complete and full_matrix else 'stage_completed' if complete else 'partial_or_failed',registered_stage_complete=complete,full_default_matrix_complete=complete and full_matrix,default_matrix_expected_runs=36,scope='Full TRAIN/VALID paired source-bundle training; exploratory development, TEST locked',expected_runs=len(jobs),complete_runs=len(runs),missing_or_invalid_runs=len(jobs)-len(runs),all_four_arm_pairs_valid=not pair_errors,pair_errors=pair_errors,registration=str(registration_path) if registration_path else None,registration_SHA256=sha256(registration_path) if registration_path else None,plots=plots,training_results_complete=complete,selected_result_policy='One checkpoint per registered run by complete VALID MAE; all paired seeds retained',TEST_used=False,completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    write_json(summary/'JOB_AUDIT.json',audits);write_json(summary/'SUMMARY_STATUS.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outputs','--output',dest='outputs',required=True)
    p.add_argument('--registration','--expected-registration',dest='registration')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--skip-checkpoint-hash',action='store_true',help='Only for local QA; never used by the official collector')
    a=p.parse_args();result=summarize(a.outputs,a.registration,not a.skip_checkpoint_hash,not a.no_plots);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()