"""Inspect a package-local queue lock, never kill a process or remove an active owner."""
import os,argparse,time
from pathlib import Path
from common import ROOT,write,event

def recover(out):
 out=Path(out).resolve();lock=out/'RUNNING.lock'
 if not lock.exists():return {'status':'no_lock'}
 raw=lock.read_text().strip()
 if not raw.isdigit():raise RuntimeError('Lock owner is incomplete/unknown; do not auto-remove: '+str(lock))
 pid=int(raw);proc=Path('/proc')/str(pid);state='not_running';cmd=[]
 if proc.is_dir():
  try:cmd=[s.decode(errors='replace') for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
  except OSError:raise RuntimeError('Lock owner exists but command cannot be verified; preserve lock')
  try:owner_cwd=(proc/'cwd').resolve(strict=True)
  except OSError:raise RuntimeError('Owner working directory cannot be verified; preserve lock')
  def owner_path(value):
   p=Path(value);return (p if p.is_absolute() else owner_cwd/p).resolve()
  script_args=[v for v in cmd if Path(v).name=='run_matrix.py']
  recognized_queue=bool(script_args)
  output_arg=None
  if '--output' in cmd:
   i=cmd.index('--output')
   if i+1>=len(cmd):raise RuntimeError('Owner output argument incomplete; preserve lock')
   output_arg=cmd[i+1]
  else:
   output_arg=next((v.split('=',1)[1] for v in cmd if v.startswith('--output=')),None)
  # Any identifiable active queue with this output, including another copy, keeps the lock.
  # Without an explicit output its default cannot safely be inferred from this process.
  if recognized_queue and (output_arg is None or owner_path(output_arg)==out):
   raise RuntimeError('An active queue owns or may own this result directory: PID '+str(pid))
  state='PID_reused_by_other_command'
 elif os.name!='posix':raise RuntimeError('Automatic stale lock inspection is Linux-only')
 # A killed scheduler can leave training children alive. Do not admit a second writer.
 for worker in Path('/proc').iterdir():
  if not worker.name.isdigit():continue
  try:wcmd=[v.decode(errors='replace') for v in (worker/'cmdline').read_bytes().split(b'\0') if v]
  except OSError:continue
  if not any(Path(v).name=='train_supplement.py' for v in wcmd):continue
  value=None
  if '--output' in wcmd:
   k=wcmd.index('--output');value=wcmd[k+1] if k+1<len(wcmd) else None
  else:value=next((v.split('=',1)[1] for v in wcmd if v.startswith('--output=')),None)
  if value is None:raise RuntimeError('Active training worker has an unverified output; preserve lock')
  try:
   wcwd=(worker/'cwd').resolve(strict=True);v=Path(value);target=(v if v.is_absolute() else wcwd/v).resolve()
  except OSError:raise RuntimeError('Active worker output cannot be resolved; preserve lock')
  if target==out/'runs':raise RuntimeError('Scheduler ended but a training child still writes this result tree: PID '+worker.name)
 if lock.read_text().strip()!=raw:raise RuntimeError('Lock changed during inspection; preserve it')
 receipt={'status':'stale_lock_recovered','old_PID':pid,'owner_state':state,'process_command_name':Path(cmd[0]).name if cmd else 'unavailable','result_root':str(out),'process_killed':False}
 write(out/('STALE_LOCK_'+time.strftime('%Y%m%d_%H%M%S')+'.json'),receipt);lock.unlink();return receipt
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();event('lock_check',**recover(a.output))
