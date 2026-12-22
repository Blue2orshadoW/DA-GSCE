"""Check public source without importing Torch or opening datasets."""
import argparse,ast,hashlib,json,sys
from pathlib import Path
SKIP={'.git','.venv','venv','__pycache__','work','outputs','checkpoints','.local'}
BANNED={'.pkl','.pickle','.pt','.pth','.ckpt','.npy','.npz','.h5','.hdf5','.safetensors','.mp4','.wav','.mp3','.avi','.mov','.csv','.jsonl','.log'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--manifest');a=p.parse_args()
    root=Path(a.root).resolve();errors=[];npy=njson=nsh=0
    for f in sorted(root.rglob('*')):
        if not f.is_file()or any(k in SKIP for k in f.relative_to(root).parts):continue
        rel=f.relative_to(root).as_posix()
        if f.suffix.lower()in BANNED:errors.append({'path':rel,'error':'private/runtime/data file in release source'})
        if f.name=='.env':errors.append({'path':rel,'error':'real environment file must not be published'})
        try:
            if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8-sig'),filename=rel);npy+=1
            if f.suffix=='.json':json.loads(f.read_text(encoding='utf-8-sig'));njson+=1
            if f.suffix=='.sh':
                nsh+=1
                if b'\r' in f.read_bytes():errors.append({'path':rel,'error':'shell script must use LF'})
        except(Exception)as exc:errors.append({'path':rel,'error':str(exc)})
    checked=0
    if a.manifest:
        m=json.loads(Path(a.manifest).read_text(encoding='utf-8-sig'))
        if not isinstance(m,dict):raise ValueError('Manifest must map relative path to SHA256')
        for rel,h in m.items():
            f=root/rel
            if not root==f.resolve() and root not in f.resolve().parents:raise ValueError('Unsafe manifest path')
            checked+=1
            if not f.is_file()or sha(f)!=h:errors.append({'path':rel,'error':'source SHA256 mismatch'})
    result={'status':'passed'if not errors else'failed','python_syntax_files':npy,'json_files':njson,'LF_shell_files':nsh,
            'manifest_files':checked,'model_calls':0,'datasets_loaded':0,'training_performed':False,'errors':errors}
    print(json.dumps(result,indent=2));return 0 if not errors else 1
if __name__=='__main__':raise SystemExit(main())
