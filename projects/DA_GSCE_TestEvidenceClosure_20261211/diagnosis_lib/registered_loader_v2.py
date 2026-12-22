"""Read-only strict loader for registered existing receivers; no training/TEST."""
import csv
from pathlib import Path
import numpy as np
import torch
import audit_receivers as assets
from explain_complete import csv_full_reference
ROOT=Path(__file__).resolve().parents[1]

def load_registered_run_v2(folder,device):
    from profiles import get_profile
    from profile_data import prepare_profile_data,collate_batch
    from receiver_complete import make_receiver
    from checkpoint_io import restore_checkpoint
    folder=Path(folder).resolve()
    for name in('best.pt','protocol.json','complete.json','valid_predictions.csv'):
        if not(folder/name).is_file():raise assets.AuditBlocked('Completed run artifact missing: '+str(folder/name))
    protocol=assets.read_json(folder/'protocol.json');complete=assets.read_json(folder/'complete.json')
    if protocol.get('arm') not in ('full','plain_concat') or complete.get('arm')!=protocol.get('arm'):
        raise assets.AuditBlocked('Only registered full or plain_concat receivers are allowed')
    profile=get_profile(protocol['dataset']);n=profile['VALID_N']
    if complete.get('status')!='completed' or complete.get('TEST_used')is not False or protocol.get('TEST_used')is not False:
        raise assets.AuditBlocked('Formal completed TRAIN/VALID run required')
    if protocol.get('smoke')or protocol.get('numeric_precision')!='FP32' or protocol.get('TF32_enabled')is not False:
        raise assets.AuditBlocked('Only accepted full FP32 TF32-off runs can be evaluated')
    if(protocol.get('train_N'),protocol.get('valid_N'))!=(profile['TRAIN_N'],n):
        raise assets.AuditBlocked('Run/profile counts differ')
    if protocol.get('model_config',{}).get('bert_injected'):
        raise assets.AuditBlocked('Random/tiny injected encoder is not a formal model')
    names={Path(k).name for k in protocol['code_SHA256']}
    required={'model.py','train_complete.py','receiver_complete.py','profile_data.py','profiles.py','dataio.py'}
    if 'checkpoint_storage'in protocol:required.add('checkpoint_io.py')
    if not required.issubset(names):raise assets.AuditBlocked('Run lacks its actual complete-model source provenance')
    for name,expected in protocol['code_SHA256'].items():
        source=ROOT/'code'/Path(name).name
        if not source.is_file()or assets.sha256(source)!=expected:
            raise assets.AuditBlocked('Training source snapshot changed: '+str(source))
    cp_path=folder/'best.pt';cp_sha=assets.sha256(cp_path)
    if cp_sha!=complete.get('checkpoint_SHA256'):raise assets.AuditBlocked('Run checkpoint SHA differs')
    import dataio
    bert=dataio.resolve_path(protocol['bert'],'directory')
    for rel,h in protocol['pretrained_bert_files_SHA256'].items():
        if not(bert/rel).is_file()or assets.sha256(bert/rel)!=h:raise assets.AuditBlocked('Pretrained BERT asset differs: '+rel)
    if not protocol['pretrained_bert_files_SHA256']:raise assets.AuditBlocked('No pretrained BERT resource registry')
    store=prepare_profile_data(protocol['dataset'],protocol['data'],protocol['descriptions'],protocol['cache'])
    manifest_sha=assets.sha256(store.path/'manifest.json')
    if manifest_sha!=protocol['data_manifest_SHA256']:raise assets.AuditBlocked('Run cache manifest differs')
    cp=torch.load(cp_path,map_location='cpu')
    if cp.get('checkpoint_format')is not None:
        storage=protocol.get('checkpoint_storage',{})
        if storage.get('helper_SHA256')!=assets.sha256(ROOT/'code/checkpoint_io.py')or 'checkpoint_io.py'not in names:
            raise assets.AuditBlocked('Checkpoint storage helper SHA is not registered/matched')
        if storage.get('format')!=cp['checkpoint_format']:
            raise assets.AuditBlocked('Checkpoint format differs from training protocol')
        if storage.get('frozen_bert_registry')!=cp.get('frozen_bert_registry'):
            raise assets.AuditBlocked('Checkpoint omission registry differs from training protocol')
    if cp.get('arm')!=protocol['arm'] or cp.get('seed')!=protocol['seed']or cp.get('epoch')!=complete.get('selected_epoch'):
        raise assets.AuditBlocked('Checkpoint identity differs from run')
    for key in('dataset','arm','seed','head_width','initial_state_SHA256','data_manifest_SHA256','code_SHA256','checkpoint_storage'):
        if cp['config'].get(key)!=protocol.get(key):raise assets.AuditBlocked('Checkpoint protocol field differs: '+key)
    if not all(not torch.is_floating_point(v)or bool(torch.isfinite(v).all())for v in cp['state'].values()):
        raise assets.AuditBlocked('Nonfinite checkpoint tensors')
    model=make_receiver(str(bert),protocol['dataset'],protocol['arm'],head_width=int(protocol['head_width']))
    checkpoint_restore=restore_checkpoint(model,cp,bert_dir=str(bert))
    if complete.get('full_state_SHA256')is not None and complete['full_state_SHA256']!=checkpoint_restore['full_state_SHA256']:
        raise assets.AuditBlocked('Reconstructed full state differs from complete marker')
    model.requires_grad_(False);model.eval().to(device)
    ref=csv_full_reference(folder/'valid_predictions.csv',n);valid=store.dataset('valid')
    if valid.ids.astype(str).tolist()!=ref['ids']or not np.array_equal(np.asarray(valid.y).reshape(-1).astype(np.float64),ref['y']):
        raise assets.AuditBlocked('Run VALID IDs/labels do not match its registered cache')
    mae=float(abs(ref['y']-ref['prediction']).mean())
    if abs(mae-complete['VALID']['MAE'])>1e-12:raise assets.AuditBlocked('Saved VALID MAE differs from complete marker')
    corr=float(np.corrcoef(ref['y'],ref['prediction'])[0,1])if np.std(ref['y'])>0 and np.std(ref['prediction'])>0 else None
    recorded=complete['VALID']['Corr']
    if not((corr is None and recorded is None)or(corr is not None and recorded is not None and abs(corr-recorded)<=1e-12)):
        raise assets.AuditBlocked('Saved VALID Corr differs from complete marker')
    return model,store,collate_batch,profile,ref,{'checkpoint_SHA256':cp_sha,'run_protocol_SHA256':assets.sha256(folder/'protocol.json'),
        'cache_manifest_SHA256':manifest_sha,'saved_VALID_CSV_SHA256':ref['SHA256'],
        'training_code_SHA256':protocol['code_SHA256'],'checkpoint_restore':checkpoint_restore,
        'model_is_random_tiny':False,'run_dir':str(folder)}


def load_matrix_record_v2(record,device,base_root):
    """Legacy handling is confined to the already-pinned single full receiver."""
    task=record['task']
    if record.get('status')!='reused_same_protocol':
        return load_registered_run_v2(record['source_folder'],device)
    expected='f18221949f6fd53b3fd49b3236a9f9c7b534a3be8635af7f1978129bc85d5992'
    if (task['dataset']!='CH_SIMSV2' or task.get('setting')!='default' or
        task['arm']!='full' or task['seed']!=2026 or
        record['complete'].get('checkpoint_SHA256')!=expected):
        raise assets.AuditBlocked('Unrecognized historical reuse for explanation')
    from profile_data import collate_batch
    from profiles import get_profile
    ctx=assets.load_locked_context(base_root,check_cache=True)
    model=assets.load_locked_model(ctx,'tuned_global',device)
    model.requires_grad_(False);model.eval()
    ref=ctx['references']['tuned_global']
    if assets.sha256(ctx['checkpoints']['tuned_global'])!=expected:
        raise assets.AuditBlocked('Legacy full checkpoint pin changed')
    expected_folder=Path(record['source_folder']).resolve()
    if (expected_folder/'best.pt').resolve()!=Path(ctx['checkpoints']['tuned_global']).resolve():
        raise assets.AuditBlocked('Historical matrix/source checkpoint paths differ')
    return model,ctx['store'],collate_batch,get_profile('CH_SIMSV2'),ref,{
        'checkpoint_SHA256':expected,'cache_manifest_SHA256':ctx['cache_manifest_SHA256'],
        'saved_VALID_CSV_SHA256':ref['SHA256'],'model_is_random_tiny':False,
        'run_dir':str(expected_folder),'historical_exact_reuse':True,
        'FINAL_STATUS_SHA256':ctx['final_SHA256']}
