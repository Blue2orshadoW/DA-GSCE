"""TRAIN/VALID-only source-encoder development; no TEST route is implemented."""
import argparse, csv, hashlib, itertools, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))

ARMS = {'frozen_global': ('frozen', 'global'),
        'tuned_global': ('last4', 'global'),
        'tuned_attention': ('last4', 'attention')}

def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    os.replace(str(tmp),str(path))

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def state_sha(state):
    h=hashlib.sha256()
    for k, v in sorted(state.items()):
        v=v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def move(batch, device):
    return {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}

def metrics(y,p):
    y=np.asarray(y,dtype=np.float64); p=np.asarray(p,dtype=np.float64)
    corr=float(np.corrcoef(y,p)[0,1]) if np.std(y)>0 and np.std(p)>0 else None
    # This task's primary score is unrounded raw MAE. The tanh score is in [-1,1].
    return {'N':len(y),'MAE':float(np.abs(y-p).mean()),'Corr':corr,
            'Acc3':float((np.searchsorted([-.1,.1],p,side='left')==np.searchsorted([-.1,.1],y,side='left')).mean())}

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); rows=[]
    for batch in loader:
        b=move(batch,device); out=model(b)
        p=out['prediction'].float().cpu().numpy()
        alpha=out['alpha'].float().cpu().numpy()
        for i,name in enumerate(batch['ids']):
            yy=float(batch['y'][i]); pp=float(p[i])
            rows.append({'id':str(name),'y':yy,'prediction':pp,'absolute_error':abs(yy-pp),
                         'alpha_GA':float(alpha[i,0]),'alpha_GV':float(alpha[i,1]),
                         'GA_available':bool(batch['description_available'][i,0]),
                         'GV_available':bool(batch['description_available'][i,1])})
    if not rows: raise RuntimeError('Empty VALID')
    if len({r['id'] for r in rows})!=len(rows): raise ValueError('Duplicate VALID IDs')
    return metrics([r['y'] for r in rows],[r['prediction'] for r in rows]),rows

def gradient_audit(model):
    result={}
    for prefix in ('bert','audio','vision','description','attention','global','head'):
        found=[(n,p) for n,p in model.named_parameters() if prefix in n]
        train=[(n,p) for n,p in found if p.requires_grad]
        grad=[p.grad for _,p in train if p.grad is not None]
        result[prefix]={'parameters':sum(p.numel() for _,p in train),
                        'gradient_tensors':len(grad),
                        'finite':all(bool(torch.isfinite(g).all()) for g in grad),
                        'norm':float(sum(float(g.detach().float().norm())**2 for g in grad)**.5)}
    result['all_finite']=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    result['total_norm']=float(sum(float(p.grad.detach().float().norm())**2 for p in model.parameters() if p.grad is not None)**.5)
    return result

def main(a):
    from dataio import prepare_data, collate_batch
    from model import SourceContextGSCE
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA required but not available')
    if a.batch_size<1 or a.accumulation<1: raise ValueError('Positive batch size/accumulation required')
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    folder=Path(a.output)/a.arm/('seed_'+str(a.seed))
    if folder.exists() and any(folder.iterdir()): raise FileExistsError('Preserve prior run; choose a new output directory: '+str(folder))
    folder.mkdir(parents=True,exist_ok=True)
    store=prepare_data(a.data,a.descriptions,a.cache)
    tr=store.dataset('train'); va=store.dataset('valid')
    if a.smoke:
        tr=torch.utils.data.Subset(tr,range(min(8,len(tr))))
        va=torch.utils.data.Subset(va,range(min(8,len(va))))
    if not a.smoke and (len(tr),len(va))!=(2722,647): raise ValueError('Full TRAIN2722/VALID647 required')
    seed_all(a.seed)
    bert_mode, fusion=ARMS[a.arm]
    model=SourceContextGSCE(a.bert,bert_trainable=bert_mode,fusion=fusion,gradient_checkpointing=(bert_mode=='last4')).to(a.device)
    if model.config.get('bert_injected') and not a.smoke: raise RuntimeError('Injected test encoder cannot be used for formal training')
    initial_sha=state_sha(model.state_dict())
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    encoder=[p for n,p in trainable if n.startswith('bert.')]
    receiver=[p for n,p in trainable if not n.startswith('bert.')]
    groups=[]
    if encoder: groups.append({'params':encoder,'lr':a.bert_lr,'name':'bert_last4'})
    if receiver: groups.append({'params':receiver,'lr':a.lr,'name':'source_context_fusion_head'})
    opt=torch.optim.AdamW(groups,weight_decay=a.weight_decay)
    amp=a.amp and a.device.startswith('cuda')
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    valid_loader=DataLoader(va,batch_size=a.eval_batch_size,num_workers=0,shuffle=False,collate_fn=collate_batch)
    protocol=dict(vars(a),train_N=len(tr),valid_N=len(va),TEST_used=False,
        data_manifest_SHA256=file_sha(store.path/'manifest.json'),code_SHA256={name:file_sha(ROOT/'code'/name) for name in ('model.py','train.py','dataio.py','diagnostic.py')},
        dataset='CH_SIMSV2_original_supervised',selection='full VALID minimum raw MAE, tolerance 1e-6',
        phase=('random_tiny_BERT_pipeline_QA_not_research_performance' if model.config.get('bert_injected') else 'real_pretrained_smoke') if a.smoke else 'exploratory_VALID_development',
        numeric_precision='fp16_autocast_gradscaler' if amp else 'FP32',TF32_enabled=False,
        model_family='independent SourceContextGSCE candidate, not complete TEXT or KuDA',
        bert_mode=bert_mode,fusion=fusion,initial_state_SHA256=initial_sha,
        loss='global-label L1 only; no VALID/TEST labels in optimization',
        parameters={'registered':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for _,p in trainable)},model_config=model.config,parameter_report=model.parameter_report(),
        pretrained_bert_files_SHA256={name:file_sha(Path(a.bert)/name) for name in ('config.json','vocab.txt','tokenizer_config.json','tokenizer.json','pytorch_model.bin','model.safetensors') if (Path(a.bert)/name).is_file()},
        gradient_accumulation=a.accumulation,effective_batch_size=a.batch_size*a.accumulation,
        input_contract='Original Chinese text_bert, A/V numeric sequences, matched pure GA/GV CLS128; GR disabled',
        diagnostic_scope='post-formation source-unit masks, with full-input encoder/attention held fixed',
        torch=torch.__version__,python=sys.version.split()[0],GPU=torch.cuda.get_device_name() if a.device.startswith('cuda') else None)
    write_json(folder/'protocol.json',protocol)
    print(json.dumps({'event':'training_started','arm':a.arm,'train_N':len(tr),'valid_N':len(va),'initial_SHA':initial_sha},ensure_ascii=False),flush=True)
    best=math.inf; remaining=a.patience; history=[]; started=time.perf_counter(); first_gradient=None
    for epoch in range(1, (1 if a.smoke else a.epochs)+1):
        model.train(); rng=torch.Generator(); rng.manual_seed(a.seed*10000+epoch)
        loader=DataLoader(tr,batch_size=a.batch_size,shuffle=True,generator=rng,num_workers=0,collate_fn=collate_batch)
        num_batches=len(loader); total=0.; seen=0; epoch_start=time.perf_counter()
        opt.zero_grad(set_to_none=True);accumulation_ids=[]
        for j,batch in enumerate(loader):
            # Matched order and stochastic seed across arms; independent of model RNG consumption.
            seed_all(a.seed*1000000+epoch*10000+j)
            accumulation_ids.extend(str(v) for v in batch['ids'])
            b=move(batch,a.device)
            group_start=(j//a.accumulation)*a.accumulation
            group_examples=min(a.batch_size*a.accumulation,len(tr)-group_start*a.batch_size)
            with torch.cuda.amp.autocast(enabled=amp):
                out=model(b); raw=(out['prediction'].float()-b['y']).abs().mean()
                loss=raw*(len(batch['ids'])/float(group_examples))
            if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite loss; nothing skipped')
            scaler.scale(loss).backward(); total+=float(raw.detach())*len(batch['ids']); seen+=len(batch['ids'])
            if (j+1)%a.accumulation==0 or j+1==num_batches:
                scaler.unscale_(opt)
                if first_gradient is None:
                    first_gradient=gradient_audit(model); write_json(folder/'first_gradient.json',first_gradient)
                    if not first_gradient['all_finite'] or first_gradient['total_norm']==0: raise RuntimeError('Gradient check failed')
                    bert_parameters=[(n,p) for n,p in model.named_parameters() if n.startswith('bert.')]
                    if bert_mode=='last4':
                        active=[p.grad for _,p in bert_parameters if p.requires_grad and p.grad is not None]
                        if not active or sum(float(g.detach().float().abs().sum()) for g in active)==0: raise RuntimeError('last4 has no active BERT gradient')
                    if any(p.grad is not None for _,p in bert_parameters if not p.requires_grad): raise RuntimeError('Frozen BERT parameter received gradient')
                try:
                    # Reject before clip_grad_norm_ multiplies gradients by a nonfinite coefficient.
                    norm=torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.,error_if_nonfinite=True)
                except RuntimeError as error:
                    bad=[]
                    for name,param in trainable:
                        if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
                            bad.append({'parameter':name,'nonfinite_elements':int((~torch.isfinite(param.grad)).sum().item())})
                    failure={'arm':a.arm,'epoch':epoch,'microbatch_1based':j+1,'accumulation_sample_IDs':accumulation_ids,
                        'precision':'fp16_autocast_gradscaler' if amp else 'FP32','grad_scale':float(scaler.get_scale()),
                        'loss':float(raw.detach()),'nonfinite_gradient_parameters':bad,'error':str(error),
                        'samples_silently_skipped':False,'weights_updated_for_this_accumulation':False,'TEST_used':False}
                    write_json(folder/'numerical_failure.json',failure)
                    raise RuntimeError('Gradient norm rejected; see '+str(folder/'numerical_failure.json')) from error
                if not bool(torch.isfinite(norm)): raise RuntimeError('Nonfinite gradient')
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True);accumulation_ids=[]
            if j==0 or (j+1)%100==0:
                print(json.dumps({'event':'train_progress','arm':a.arm,'epoch':epoch,'batch':j+1,'batches':num_batches,'loss':float(raw.detach()),'seconds':time.perf_counter()-epoch_start}),flush=True)
        met,rows=evaluate(model,valid_loader,a.device)
        selected=met['MAE']<best-1e-6
        if selected:
            best=met['MAE']; remaining=a.patience
            # BERT snapshot is included here: it has trainable last4 tensors. Never strip it from restore.
            tmp=folder/'best.pt.tmp'; torch.save({'state':model.state_dict(),'epoch':epoch,'arm':a.arm,'seed':a.seed,'config':protocol},tmp); os.replace(str(tmp),str(folder/'best.pt'))
        else: remaining-=1
        row={'epoch':epoch,'train_MAE':total/seen,'VALID':met,'selected':selected,'epoch_seconds':time.perf_counter()-epoch_start,
             'elapsed_seconds':time.perf_counter()-started,'peak_GPU_allocated_GiB':torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None}
        history.append(row); write_json(folder/'history.json',history)
        print(json.dumps({'event':'epoch','arm':a.arm,**row}),flush=True)
        if remaining<=0: break
    cp=torch.load(folder/'best.pt',map_location=a.device); model.load_state_dict(cp['state'],strict=True)
    met,rows=evaluate(model,valid_loader,a.device)
    selected_record=next(r for r in history if r['epoch']==cp['epoch'])
    reload_gap=abs(met['MAE']-selected_record['VALID']['MAE'])
    if reload_gap>1e-6: raise RuntimeError('Selected checkpoint does not reproduce saved VALID MAE')
    from diagnostic import first_record_diagnostic
    write_json(folder/'selected_diagnostic_replay.json',first_record_diagnostic(model,move(next(iter(valid_loader)),a.device)))
    with open(folder/'valid_predictions.csv','w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={'status':'smoke_passed' if a.smoke else 'completed','arm':a.arm,'seed':a.seed,'selected_epoch':cp['epoch'],
            'VALID':met,'parameters':protocol['parameters'],'initial_state_SHA256':initial_sha,
            'selected_reload_MAE_gap':reload_gap,'checkpoint_SHA256':file_sha(folder/'best.pt'),'seconds':time.perf_counter()-started,'TEST_used':False}
    write_json(folder/'complete.json',result); print('COMPLETE '+json.dumps(result),flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--bert',required=True);p.add_argument('--descriptions',required=True)
    p.add_argument('--cache',default=str(ROOT/'.cache'/'trainvalid'));p.add_argument('--output',default=str(ROOT/'outputs'/'development'))
    p.add_argument('--arm',choices=list(ARMS),required=True);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--patience',type=int,default=6)
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--eval-batch-size',type=int,default=4);p.add_argument('--accumulation',type=int,default=8)
    p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--bert-lr',type=float,default=2e-5);p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--device',default='cuda');p.add_argument('--amp',action='store_true');p.add_argument('--smoke',action='store_true')
    return p

if __name__=='__main__':
    args=parser().parse_args()
    try: main(args)
    except Exception as e:
        print(json.dumps({'event':'failed','arm':args.arm,'error':repr(e),'TEST_used':False}),flush=True);raise