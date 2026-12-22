"""Read NumPy pickle metadata without allocating large feature payloads.

Only a restricted NumPy reconstruction is allowed; arbitrary pickle globals
are rejected. Large buffers are skipped, then inspected via read-only memmaps.
Test target values are not materialized or summarized.
"""
import argparse
import json
import pickle
from pathlib import Path
import struct
import numpy as np


class BufferRef:
    def __init__(self,path,offset,size):
        self.path,self.offset,self.size=path,offset,size


class ArrayProxy:
    def __setstate__(self,state):
        _,self.shape,self.dtype,self.fortran,self.data=state
        self.dtype=np.dtype(self.dtype)
        self.nbytes=int(np.prod(self.shape,dtype=np.int64))*self.dtype.itemsize
        if isinstance(self.data,BufferRef) and self.nbytes!=self.data.size:
            raise ValueError('Array and payload sizes disagree')

    def array(self):
        order='F' if self.fortran else 'C'
        if isinstance(self.data,BufferRef):
            return np.memmap(str(self.data.path),mode='r',dtype=self.dtype,offset=self.data.offset,shape=self.shape,order=order)
        if isinstance(self.data,(bytes,bytearray)):
            return np.frombuffer(self.data,dtype=self.dtype).reshape(self.shape,order=order)
        return np.asarray(self.data,dtype=self.dtype).reshape(self.shape,order=order)


def reconstruct(*args):
    return ArrayProxy()


class MetadataReader(pickle._Unpickler):
    def __init__(self,stream,path):
        super().__init__(stream)
        self.stream,self.path=stream,path

    def find_class(self,module,name):
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name=='_reconstruct':
            return reconstruct
        if module=='numpy' and name=='ndarray':
            return ArrayProxy
        if module=='numpy' and name=='dtype':
            return np.dtype
        raise pickle.UnpicklingError('Unsupported pickle global: %s.%s'%(module,name))

    def buffer(self,length):
        if length<=512*1024:
            return self.read(length)
        frame=self._unframer.current_frame
        if frame is not None:
            remaining=len(frame.getbuffer())-frame.tell()
            if remaining:
                if remaining<length:
                    raise pickle.UnpicklingError('Buffer crosses a pickle frame boundary')
                return frame.read(length)
            self._unframer.current_frame=None
        offset=self.stream.tell()
        if offset+length>self.path.stat().st_size:
            raise pickle.UnpicklingError('Buffer extends beyond input file')
        self.stream.seek(length,1)
        return BufferRef(self.path,offset,length)

    def load_binbytes(self):
        self.append(self.buffer(struct.unpack('<I',self.read(4))[0]))

    def load_binbytes8(self):
        self.append(self.buffer(struct.unpack('<Q',self.read(8))[0]))

    def load_frame(self):
        size=struct.unpack('<Q',self.read(8))[0]
        if size>16*1024*1024:
            raise pickle.UnpicklingError('Unexpectedly large metadata frame')
        self._unframer.load_frame(size)

    dispatch=pickle._Unpickler.dispatch.copy()
    dispatch[pickle.BINBYTES[0]]=load_binbytes
    dispatch[pickle.BINBYTES8[0]]=load_binbytes8
    dispatch[pickle.FRAME[0]]=load_frame


def description(value):
    if isinstance(value,ArrayProxy):
        return dict(type='ndarray',shape=list(value.shape),dtype=str(value.dtype),nbytes=value.nbytes,
                    payload_skipped=isinstance(value.data,BufferRef))
    if isinstance(value,dict):
        return dict(type='dict',keys=list(value))
    if isinstance(value,(list,tuple)):
        return dict(type=type(value).__name__,length=len(value),item_type=type(value[0]).__name__ if value else None)
    return dict(type=type(value).__name__)


def values(value):
    return value.array() if isinstance(value,ArrayProxy) else np.asarray(value)


def numeric_summary(value):
    x=np.asarray(value,dtype=float).reshape(-1)
    finite=np.isfinite(x);valid=x[finite]
    out=dict(count=len(x),finite=int(finite.sum()),minimum=float(valid.min()) if len(valid) else None,
             maximum=float(valid.max()) if len(valid) else None,mean=float(valid.mean()) if len(valid) else None)
    if len(valid):
        unique,count=np.unique(valid,return_counts=True)
        out['quantiles']=np.quantile(valid,[0,.25,.5,.75,1]).tolist()
        if len(unique)<=31:
            out['value_counts']={str(k):int(v) for k,v in zip(unique,count)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();path=a.input.resolve();before=path.stat()
    with path.open('rb') as stream:
        data=MetadataReader(stream,path).load()
    out=dict(path=str(path),bytes=before.st_size,root_keys=list(data),splits={},
             test_target_values_inspected=False,large_feature_buffers_not_loaded=True)
    for name,split in data.items():
        if not isinstance(split,dict):
            out['splits'][name]=description(split);continue
        result=dict(fields={key:description(value) for key,value in split.items()})
        for field in ('id','raw_text'):
            if field in split:
                x=values(split[field]).reshape(-1)
                result[field+'_structure']=dict(count=len(x),unique=int(len(set(map(str,x)))) if field=='id' else None,
                    train_examples=[str(x[i]) for i in range(min(3,len(x)))] if name=='train' else None)
        result['lengths']={key:numeric_summary(values(value)) for key,value in split.items() if 'length' in key.lower()}
        if name!='test':
            result['labels']={key:numeric_summary(values(value)) for key,value in split.items()
                              if 'label' in key.lower() and isinstance(value,(ArrayProxy,list)) and np.issubdtype(values(value).dtype,np.number)}
        if name=='train':
            result['feature_sample_quality']={}
            for modality in ('text','audio','vision'):
                if modality not in split:continue
                array=values(split[modality]);indices=np.unique(np.linspace(0,len(array)-1,min(32,len(array))).astype(int))
                sample=np.asarray(array[indices])
                result['feature_sample_quality'][modality]=dict(sampled_rows=len(indices),finite_fraction=float(np.isfinite(sample).mean()),
                    all_zero_position_fraction=float((np.nan_to_num(sample)==0).all(-1).mean()))
            bert=values(split['text_bert'])
            result['bert_structure']=dict(ids_integral=bool(np.all(bert[:,0,:]==np.floor(bert[:,0,:]))),
                id_range=[float(bert[:,0,:].min()),float(bert[:,0,:].max())],
                mask_values=np.unique(bert[:,1,:]).tolist(),type_values=np.unique(bert[:,2,:]).tolist(),
                text_valid_lengths=numeric_summary(bert[:,1,:].sum(1)),
                training_first_ids=bert[0,0,:int(bert[0,1,:].sum())].astype(int).tolist())
            result['annotation_counts']={str(k):int(v) for k,v in zip(*np.unique(values(split['annotations']),return_counts=True))}
        if name in ('train','valid'):
            labels={m:values(split['regression_labels_'+m]).reshape(-1) for m in ('T','A','V')}
            pairs={}
            for first,second in (('T','A'),('T','V'),('A','V')):
                left,right=labels[first],labels[second]
                pairs[first+'_'+second]=dict(strict_opposite_sign_count=int((left*right<0).sum()),
                    strict_opposite_sign_fraction=float((left*right<0).mean()),
                    three_way_sign_difference_fraction=float((np.sign(left)!=np.sign(right)).mean()),
                    mean_absolute_label_difference=float(np.abs(left-right).mean()))
            result['observed_modality_label_relations']=pairs
        out['splits'][name]=result
    names=('train','valid','test')
    ids={name:set(map(str,values(data[name]['id']).reshape(-1))) for name in names}
    groups={name:{x.split('$_$')[0] for x in value} for name,value in ids.items()}
    out['split_identity_audit']=dict(total_samples=sum(len(values(data[name]['id'])) for name in names),
        video_counts={name:len(value) for name,value in groups.items()},
        overlaps={a+'_'+b:dict(sample_id_count=len(ids[a]&ids[b]),video_prefix_count=len(groups[a]&groups[b]))
                  for a,b in (('train','valid'),('train','test'),('valid','test'))},
        speaker_identity_available=any('speaker' in field.lower() for field in data['train']),
        per_position_timestamps_available=any('time' in field.lower() for field in data['train']))
    assert path.stat().st_size==before.st_size and path.stat().st_mtime_ns==before.st_mtime_ns
    out['source_file_unchanged']=True
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(out,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
