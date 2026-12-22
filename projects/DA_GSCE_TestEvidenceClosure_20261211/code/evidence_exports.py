"""Native formed-source replay and read-only fine-trace capture."""
import hashlib
import numpy as np
from closure_support import require
SOURCES=('T','A','V','GA','GV')
def source_state_replay(model,adapter,e):
 from explain_receiver_v2 import native_scores
 registry=adapter.registry(e);source_by_index={v['index']:v['source']for v in registry};mapping=np.asarray([SOURCES.index(source_by_index[i])for i in range(adapter.n)])
 requested=np.asarray([[bool((i>>(4-j))&1)for j in range(5)]for i in range(32)],bool);masks=requested[:,mapping];present=e['present'][0].cpu().numpy();q=native_scores(model,adapter,e,masks);available=np.asarray([present[mapping==j].any()for j in range(5)])
 out=[]
 for i in range(32):
  effective=requested[i]&available;out.append(dict(state_id=i,requested_bits=''.join('1'if x else'0'for x in requested[i]),effective_bits=''.join('1'if x else'0'for x in effective),kept_sources='+'.join(s for s,on in zip(SOURCES,requested[i])if on)or'none',native_score=float(q[i]*model.scale),q=float(q[i]),native_scale=float(model.scale),scope='fixed formed-evidence input intervention; not retraining or raw-input reencoding'))
 return out

class TraceCollector:
 def __init__(self):self.c=[];self.present=[];self.ids=[];self.indices=[];self.unit_ids=None;self.constants=None;self.captured=None
 def install(self,adapter):
  require(not hasattr(self,'_original'),'Trace capture already installed');self._adapter=adapter;self._original=adapter.extract_trace
  def capture(*args,**kwargs):
   t=self._original(*args,**kwargs);self.captured=t;return t
  adapter.extract_trace=capture
 def restore(self):
  self._adapter.extract_trace=self._original;del self._original;del self._adapter
 def append(self,sid,e,factual_trace_raw):
  t=self.captured;require(t is not None,'Fine trace was not captured');present=e['present'][0].cpu().numpy().astype(bool);n=len(present);c=np.zeros((n,len(t.b)),np.float64);c[np.asarray(t.unit_indices,dtype=int)]=np.asarray(t.c,np.float64)
  constants=(np.asarray(t.b,np.float64).copy(),np.asarray(t.w,np.float64).copy(),float(t.o),float(t.scale))
  if self.constants is None:self.constants=constants
  else:
   for a,b in zip(self.constants,constants):require(np.array_equal(a,b),'Head constants changed within frozen job')
  raw=float(np.tanh(np.maximum(t.b+c[present].sum(0),0.)@t.w+t.o)*t.scale);require(abs(raw-factual_trace_raw)<1e-10,'Captured coefficients do not reconstruct factual trace')
  self.ids.append(sid);self.present.append(present);self.c.append(c);self.indices.append(np.pad(np.asarray(t.unit_indices,np.int64),(0,n-len(t.unit_indices)),constant_values=-1));self.unit_ids=np.asarray(e['unit_ids']);self.captured=None
 def save(self,path):
  b,w,o,s=self.constants;np.savez_compressed(path,ids=np.asarray(self.ids),present=np.asarray(self.present,bool),c_full=np.asarray(self.c,np.float64),b=b,w=w,o=np.asarray(o),native_scale=np.asarray(s),unit_indices=np.arange(len(self.present[0])),compact_unit_indices=np.asarray(self.indices,np.int64),compact_counts=np.asarray(self.present,bool).sum(1),unit_ids=self.unit_ids)
  h=hashlib.sha256()
  with open(path,'rb')as f:
   for v in iter(lambda:f.read(1<<20),b''):h.update(v)
  return dict(N=len(self.ids),c_shape=list(np.asarray(self.c).shape),SHA256=h.hexdigest(),dtype='float64',formula='native_scale*tanh(o+w@relu(b+sum_i(g_i*c_full_i)))',scope='derived finite formed-evidence numerical trace; new grid replay is not new native GPU verification')