"""Process and exclusive-lock utilities; never start a training process."""
import errno,hashlib,json,os,time
from pathlib import Path
WATCHED={'run_project.py','run_complete_matrix.py','train_complete.py','explain_complete.py','collect_complete.py','resume_explanations_only.py','run_manuscript_ready_v2.py','explain_receiver_v2.py','collect_manuscript_ready_v2.py'}
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.recovery.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(str(tmp),str(p))

def event(kind,**v):
    print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=kind,**v),ensure_ascii=False),flush=True)

def pid_exists(pid):
    if pid<=0:return False
    try:os.kill(pid,0);return True
    except OSError as e:
        if e.errno==errno.ESRCH:return False
        raise

def active_processes(root,proc=Path('/proc'),exclude=None):
    root=Path(root).resolve();exclude=set(exclude or ())|{os.getpid()};found=[]
    for folder in proc.iterdir():
        if not folder.name.isdigit() or int(folder.name) in exclude:continue
        try:
            argv=[x.decode('utf-8',errors='replace') for x in (folder/'cmdline').read_bytes().split(b'\0') if x]
            if not any(Path(x).name in WATCHED for x in argv):continue
            cwd=(folder/'cwd').resolve(strict=True)
            same=cwd==root
            for token in argv:
                candidate=Path(token)
                if not candidate.is_absolute():
                    if candidate.name not in WATCHED:continue
                    candidate=cwd/candidate
                try:
                    if os.path.commonpath([str(candidate.resolve()),str(root)])==str(root):same=True
                except (ValueError,OSError):pass
            if same:found.append({'pid':int(folder.name),'argv':argv,'cwd':str(cwd)})
        except (FileNotFoundError,ProcessLookupError,PermissionError,OSError):continue
    return found

def acquire_lock(path,backup):
    path=Path(path)
    if path.exists():
        text=path.read_text().strip()
        if not text.isdigit():raise RuntimeError('Unrecognized lock preserved: '+str(path))
        if pid_exists(int(text)):raise RuntimeError('Lock PID still exists; preserved without signaling it: '+text)
        backup.mkdir(parents=True,exist_ok=True)
        target=backup/path.name
        if target.exists():raise RuntimeError('Lock backup already exists')
        os.rename(str(path),str(target))
        event('stale_lock_preserved',old_PID=int(text),backup=str(target))
    fd=os.open(str(path),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:os.write(fd,str(os.getpid()).encode());stat=os.fstat(fd)
    finally:os.close(fd)
    return (stat.st_dev,stat.st_ino)

def release_lock(path,identity):
    path=Path(path)
    try:
        st=path.stat()
        if (st.st_dev,st.st_ino)==identity and path.read_text().strip()==str(os.getpid()):path.unlink()
    except FileNotFoundError:pass
