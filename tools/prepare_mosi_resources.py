"""Bind user-owned MOSI assets. Check all cache/BERT SHA pins; no model forward."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'projects/DA_GSCE_MOSI_LocalRefine_20261219/stage1/package'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache');p.add_argument('--data');p.add_argument('--descriptions');p.add_argument('--cache-root')
    p.add_argument('--bert',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    if a.cache and any((a.data,a.descriptions,a.cache_root)):p.error('Use either --cache or all of --data --descriptions --cache-root')
    if not a.cache and not all((a.data,a.descriptions,a.cache_root)):p.error('Supply --cache or all of --data --descriptions --cache-root')
    out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Refuse to overwrite resource receipt: '+str(out))
    # Deliberately import numerical/data readers only after argparse help.
    sys.path[:0]=[str(PACKAGE/'code'),str(PACKAGE/'original/code'),str(PACKAGE/'original')]
    from data_cache import audit_cache
    from resources import audit_bert
    pins=json.loads((PACKAGE/'configs/resource_pins.json').read_text(encoding='utf-8-sig'))
    if a.cache:cache=Path(a.cache).resolve()
    else:
        from profile_data import prepare_profile_data
        store=prepare_profile_data('MOSI',a.data,a.descriptions,a.cache_root);cache=store.path.resolve()
    cache_info=audit_cache(cache,'MOSI',check_files=True)
    bert_info=audit_bert(a.bert,'MOSI',pins)
    result={'status':'ready_for_local_probe','local_exploration':True,'datasets':{'MOSI':{'cache':cache_info,'bert':bert_info}},
            'scope':'local TRAIN/VALID assets verified; no TEST construction, training or model forward','model_calls':0}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'output':str(out),'model_calls':0},indent=2))
if __name__=='__main__':main()
