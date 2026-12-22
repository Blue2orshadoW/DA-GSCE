"""Read-only failure triage. Does not import torch, inspect datasets or launch jobs."""
import argparse,json,re
from pathlib import Path
ARMS=('frozen_global','tuned_global','tuned_attention')

def excerpt(path):
    if not path.is_file():return {'exists':False}
    text=path.read_text(encoding='utf-8-sig',errors='replace');lines=text.splitlines()
    primary=re.compile(r'Traceback|\b(?:AssertionError|ValueError|FileNotFoundError|RuntimeError|ImportError|ModuleNotFoundError|TypeError|NameError|OSError)\b|out of memory|No such file|No space left|command not found',re.I)
    hits=[i for i,s in enumerate(lines) if primary.search(s) and 'missing arm:' not in s and 'code/collect.py' not in s]
    start=max(0,hits[0]-2) if hits else max(0,len(lines)-16)
    chosen=lines[start:min(len(lines),start+65)]
    return {'exists':True,'first_error_line':hits[0]+1 if hits else None,'excerpt_start_line':start+1,
            'excerpt':[s[:1600]+(' [line truncated]' if len(s)>1600 else '') for s in chosen]}

def inspect(root):
    root=Path(root);out=root/'outputs';result={'project':str(root.resolve()),'read_only':True,'primary_stage':'not_determined','primary_errors':[],'preflight':None,'arms':{},'logs':{}}
    pref=out/'preflight.json'
    if pref.is_file():
        try:
            j=json.loads(pref.read_text(encoding='utf-8-sig'))
            result['preflight']={k:j.get(k) for k in ('status','full_training_ready','errors','warnings','resolved')}
            if j.get('errors') or not j.get('full_training_ready',False):
                result['primary_stage']='preflight';result['primary_errors']=j.get('errors') or ['preflight did not establish full_training_ready']
        except Exception as e:result['primary_errors'].append('Cannot parse preflight.json: '+repr(e))
    for arm in ARMS:
        base=out/'development'/arm
        runs=[]
        for folder in sorted(base.glob('seed_*')) if base.is_dir() else []:
            runs.append({'run':str(folder.relative_to(root)),'files':{x:(folder/x).is_file() for x in ('protocol.json','history.json','first_gradient.json','best.pt','complete.json')}})
        result['arms'][arm]=runs
    names=['launch_all.log','worker_gpu0.log','worker_gpu1.log','logs/frozen_global.log','logs/tuned_global.log','logs/tuned_attention.log']
    for name in names:result['logs'][name]=excerpt(out/name)
    if result['primary_stage']=='not_determined':
        if any(result['logs'][n]['exists'] for n in ('worker_gpu0.log','worker_gpu1.log')):
            result['primary_stage']='worker_or_training; read first error excerpts'
        elif result['preflight'] and result['preflight'].get('full_training_ready'):
            result['primary_stage']='between_preflight_and_workers_or_manual_collection; read launch_all.log'
        else:result['primary_stage']='startup_or_missing_preflight; read launch_all.log'
    result['interpretation']='Missing-arm messages describe absent completion artifacts. They do not establish the original cause and do not imply dataset paths are wrong.'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default=str(Path(__file__).resolve().parents[1]));a=p.parse_args()
    print(json.dumps(inspect(a.project),ensure_ascii=False,indent=2))