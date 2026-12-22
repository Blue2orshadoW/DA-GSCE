"""Repair only Windows separators in the original-code pin manifest.

All original file SHA256 values must still match. No hash check is disabled.
Run from this extracted package: python3 scripts/fix_windows_paths.py
"""
from pathlib import Path, PurePosixPath
import hashlib,json,shutil,time
root=Path(__file__).resolve().parents[1]
p=root/'configs/original_code_SHA256.json'
old=json.loads(p.read_text(encoding='utf-8-sig'))
fixed={k.replace('\\','/'):v for k,v in old.items()}
if len(fixed)!=len(old):raise RuntimeError('Normalized paths collide; stopped without changes')
for name,digest in fixed.items():
    rel=PurePosixPath(name)
    if rel.is_absolute()or '..'in rel.parts:raise RuntimeError('Unsafe manifest path: '+name)
    target=root/'original'/Path(*rel.parts)
    if not target.is_file()or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Original file is absent or its contents differ: '+str(target))
if old!=fixed:
    backup=p.with_name(p.stem+'.before_pathfix_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
    shutil.copy2(p,backup)
    tmp=p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(fixed,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(p)
print(json.dumps(dict(status='paths_fixed_and_all_original_SHA_verified',files=len(fixed),changed=old!=fixed,model_or_training_settings_changed=False),ensure_ascii=False))
