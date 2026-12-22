"""Lossless frozen-pretrained BERT checkpoint storage. Python3.8/Torch1.9.

Only frozen embeddings/encoder PARAMETERS equal to a real local pretrained
reference can be omitted. Buffers, pooler, trained BERT and every receiver tensor
remain stored. All operations preserve RNG streams and model trainability/mode.
"""
import contextlib, hashlib, json, os, random
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch

FORMAT_DELTA='frozen_bert_delta_v1'
FORMAT_FULL='full_state_v1'
REFERENCE_FILES=('config.json','vocab.txt','tokenizer_config.json','tokenizer.json',
                 'pytorch_model.bin','model.safetensors','pytorch_model.bin.index.json','model.safetensors.index.json')

class CheckpointIntegrityError(RuntimeError):pass

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def tensor_sha(tensor):
    t=tensor.detach().cpu().contiguous()
    h=hashlib.sha256();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes());return h.hexdigest()

def state_sha(state):
    # Identical to the existing training initial_state_SHA256 convention.
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        t=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()

def _registry_sha(registry):
    data={k:v for k,v in registry.items()if k!='registry_SHA256'}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def eligible_name(name):
    return name.startswith('bert.embeddings.')or name.startswith('bert.encoder.')

@contextlib.contextmanager
def preserved_rng():
    py=random.getstate();np_state=np.random.get_state();cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all()if torch.cuda.is_available()else None
    try:yield
    finally:
        random.setstate(py);np.random.set_state(np_state);torch.set_rng_state(cpu)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)

def _reference_files(folder):
    folder=Path(folder)
    if not folder.is_dir():raise CheckpointIntegrityError('Local pretrained BERT directory missing: '+str(folder))
    names=set(n for n in REFERENCE_FILES if(folder/n).is_file())
    # Also cover every local shard referenced by either supported index format.
    for name in ('pytorch_model.bin.index.json','model.safetensors.index.json'):
        if(folder/name).is_file():
            data=json.loads((folder/name).read_text(encoding='utf8'))
            for shard in data.get('weight_map',{}).values():
                if Path(shard).name!=shard:raise CheckpointIntegrityError('Unsafe pretrained shard path')
                names.add(shard)
    if 'config.json'not in names or not any(n in names for n in ('pytorch_model.bin','model.safetensors','pytorch_model.bin.index.json','model.safetensors.index.json')):
        raise CheckpointIntegrityError('A real pretrained config and weight file are required')
    return {n:file_sha(folder/n)for n in sorted(names)}

def _load_reference(folder,expected_files=None):
    from transformers import BertModel
    files=_reference_files(folder)
    if expected_files is not None and files!=expected_files:
        raise CheckpointIntegrityError('Local pretrained file registry differs from checkpoint origin')
    with preserved_rng():
        reference,info=BertModel.from_pretrained(str(folder),local_files_only=True,output_loading_info=True)
    def active(name):
        name=str(name);name=name[5:]if name.startswith('bert.')else name
        return not name.startswith('pooler.')
    missing=[n for n in info.get('missing_keys',[])if active(n)]
    mismatch=[n for n in info.get('mismatched_keys',[])if active(n[0]if isinstance(n,(tuple,list))else n)]
    if missing or mismatch or info.get('error_msgs'):
        raise CheckpointIntegrityError('Incomplete active local pretrained BERT reference')
    return reference.state_dict(),files

def register_frozen_bert(model,bert_dir):
    """Register before optimization, without changing model or RNG state.

    Explicit injected random encoders have no pretrained omission privileges;
    normal-entry synthetic smoke therefore continues storing its complete state.
    """
    state=model.state_dict();params=dict(model.named_parameters())
    registry={'schema':FORMAT_DELTA,'omitted':{},'kept_frozen_not_equal':[],
              'reference_files_SHA256':{},'reference_directory':str(bert_dir),
              'scope':'frozen BERT embeddings/encoder parameters only; all other tensors stored',
              'injected_encoder':bool(getattr(model,'config',{}).get('bert_injected'))}
    if not registry['injected_encoder']:
        reference,files=_load_reference(bert_dir);registry['reference_files_SHA256']=files
        for name,param in params.items():
            if not eligible_name(name)or param.requires_grad:continue
            ref_name=name[len('bert.'):]
            if ref_name not in reference:raise CheckpointIntegrityError('Pretrained parameter absent: '+ref_name)
            digest=tensor_sha(state[name]);reference_digest=tensor_sha(reference[ref_name])
            if digest!=reference_digest:
                registry['kept_frozen_not_equal'].append(name);continue
            registry['omitted'][name]={'tensor_SHA256':digest,'shape':list(state[name].shape),
                'dtype':str(state[name].dtype),'numel':state[name].numel(),
                'bytes':state[name].numel()*state[name].element_size()}
        del reference
    registry['omitted_parameter_count']=sum(x['numel']for x in registry['omitted'].values())
    registry['omitted_tensor_bytes']=sum(x['bytes']for x in registry['omitted'].values())
    registry['registry_SHA256']=_registry_sha(registry)
    return registry

def make_checkpoint(model,metadata,registry):
    if _registry_sha(registry)!=registry.get('registry_SHA256'):
        raise CheckpointIntegrityError('Frozen registry was changed after registration')
    state=model.state_dict();params=dict(model.named_parameters());omitted=registry['omitted']
    for name,record in omitted.items():
        if not eligible_name(name)or name not in params or params[name].requires_grad:
            raise CheckpointIntegrityError('Omitted parameter is no longer an eligible frozen BERT tensor: '+name)
        if name not in state or tensor_sha(state[name])!=record['tensor_SHA256']:
            raise CheckpointIntegrityError('Frozen omitted tensor changed during training: '+name)
    full_hash=state_sha(state)
    included=OrderedDict((k,v.detach().cpu().clone())for k,v in state.items()if k not in omitted)
    payload=dict(metadata)
    if 'state'in payload:raise CheckpointIntegrityError('Metadata must not supply a replacement state')
    total=sum(v.numel()*v.element_size()for v in state.values())
    saved=sum(v.numel()*v.element_size()for v in included.values())
    payload.update(checkpoint_format=FORMAT_DELTA if omitted else FORMAT_FULL,state=included,
        frozen_bert_registry=registry,full_state_SHA256=full_hash,
        included_state_SHA256=state_sha(included),
        storage={'full_tensor_bytes':total,'stored_tensor_bytes':saved,'omitted_tensor_bytes':total-saved,
                 'stored_tensors':len(included),'omitted_tensors':len(omitted),
                 'lossless':True,'pretrained_source_required':bool(omitted)})
    return payload

def save_checkpoint(path,model,metadata,registry):
    payload=make_checkpoint(model,metadata,registry);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(payload,tmp);os.replace(str(tmp),str(path))
    return {'checkpoint_format':payload['checkpoint_format'],'full_state_SHA256':payload['full_state_SHA256'],
            'storage':payload['storage'],'file_bytes':path.stat().st_size}

def restore_checkpoint(model,checkpoint,bert_dir=None):
    """Reconstruct, hash-check and strict-load; supports unchanged legacy full CPs.

    A current local pretrained reference is read and checked before delta restore.
    No train/eval mode, requires_grad or RNG stream is changed.
    """
    cp=torch.load(checkpoint,map_location='cpu',weights_only=False)if isinstance(checkpoint,(str,Path))else checkpoint
    if not isinstance(cp,dict)or not isinstance(cp.get('state'),dict):
        raise CheckpointIntegrityError('Checkpoint must contain a state mapping')
    fmt=cp.get('checkpoint_format')
    if fmt not in(None,FORMAT_FULL,FORMAT_DELTA):raise CheckpointIntegrityError('Unknown checkpoint storage format')
    included=cp['state']
    if not all(isinstance(v,torch.Tensor)and(not torch.is_floating_point(v)or bool(torch.isfinite(v).all()))for v in included.values()):
        raise CheckpointIntegrityError('Stored state contains nonfinite or invalid tensors')
    if fmt is not None and state_sha(included)!=cp.get('included_state_SHA256'):
        raise CheckpointIntegrityError('Stored included-state SHA differs')
    omitted={};reference=None
    if fmt==FORMAT_DELTA:
        registry=cp.get('frozen_bert_registry',{})
        if _registry_sha(registry)!=registry.get('registry_SHA256'):
            raise CheckpointIntegrityError('Frozen origin registry SHA differs')
        omitted=registry.get('omitted',{})
        if not omitted:raise CheckpointIntegrityError('Delta format has no omitted tensors')
        if bert_dir is None:raise CheckpointIntegrityError('Explicit current local pretrained BERT directory required')
        reference,_=_load_reference(bert_dir,registry['reference_files_SHA256'])
        current=model.state_dict();params=dict(model.named_parameters())
        for name,record in omitted.items():
            if not eligible_name(name)or name not in params or params[name].requires_grad:
                raise CheckpointIntegrityError('Invalid/future-trainable omitted tensor: '+name)
            ref_name=name[len('bert.'):]
            if name in included or ref_name not in reference or name not in current:
                raise CheckpointIntegrityError('Missing/overlapping reconstruction tensor: '+name)
            if tensor_sha(reference[ref_name])!=record['tensor_SHA256']:
                raise CheckpointIntegrityError('Current pretrained tensor SHA differs: '+name)
            if tensor_sha(current[name])!=record['tensor_SHA256']:
                raise CheckpointIntegrityError('Receiver frozen initialization differs from pretrained registry: '+name)
        full=OrderedDict((name,reference[name[len('bert.'):]]if name in omitted else included[name])
                         for name in current)
        if set(full)!=set(included)|set(omitted):raise CheckpointIntegrityError('Checkpoint reconstruction key set differs')
    else:full=included
    digest=state_sha(full)
    if fmt is not None and digest!=cp.get('full_state_SHA256'):
        raise CheckpointIntegrityError('Reconstructed full-state SHA differs')
    model.load_state_dict(full,strict=True)
    loaded=state_sha(model.state_dict())
    if loaded!=digest:raise CheckpointIntegrityError('Strict-loaded receiver full-state SHA differs')
    return {'checkpoint_format':fmt or'legacy_full','full_state_SHA256':digest,
            'omitted_tensors':len(omitted),'strict_load':True,
            'local_pretrained_tensor_SHA_checked':bool(omitted),'legacy_external_file_SHA_required':fmt is None}
