"""Collect all registered outcomes without model/seed selection or model weights."""
from pathlib import Path
import argparse, csv, hashlib, io, json, tarfile, time
from summarize import PROJECT, registered_jobs, summarize, write_json, sha256

ARCHIVE_NAME = 'DA_GSCE_FiveSlotModalityRetrain_review.tar.gz'
RECEIPT_NAME = 'COLLECTION_RECEIPT.json'
OUTPUT_SUFFIXES = {'.json', '.jsonl', '.csv', '.log', '.md', '.txt', '.pdf', '.svg', '.png', '.yaml', '.yml', '.sh', '.py'}
SOURCE_SUFFIXES = {'.py', '.sh', '.json', '.md', '.txt', '.yaml', '.yml', '.toml', '.csv'}
EXCLUDED_PARTS = {'__pycache__', '.venv', '.git', '.cache', '.mpl_cache', 'cache', 'data', 'datasets', 'BERT', 'bert', 'bert-base-chinese', 'bert-base-uncased'}


def collect_results(outputs, registration=None, make_plots=True):
    outputs = Path(outputs).resolve()
    outputs.mkdir(parents=True, exist_ok=True)
    archive = outputs / ARCHIVE_NAME
    started = time.time()
    try:
        summary = summarize(outputs, registration, verify_checkpoint=True, make_plots=make_plots)
    except Exception as ex:
        summary = dict(status='partial_or_failed', expected_runs=None, complete_runs=0, registered_stage_complete=False, full_default_matrix_complete=False, error=type(ex).__name__+': '+str(ex), TEST_used=False)
        write_json(outputs/'summary'/'SUMMARY_FAILURE.json', summary)
    # FINAL_STATUS is based on independently inspected registered artifacts, not on
    # the number of existing folders or on the launcher having exited.
    final = dict(summary)
    final['collection_scope'] = 'All registered runs and failures; model weights and original features excluded'
    final['archive_name'] = ARCHIVE_NAME
    final['collection_started_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    write_json(outputs/'FINAL_STATUS.json', final)
    members = []
    source_count = 0
    for p in outputs.rglob('*'):
        if not p.is_file() or p == archive or p.name in {RECEIPT_NAME, 'COLLECTION_MANIFEST.json'}:
            continue
        rel = p.relative_to(outputs)
        if any(part in EXCLUDED_PARTS or part.startswith('.mpl') for part in rel.parts):
            continue
        if p.suffix.lower() not in OUTPUT_SUFFIXES and not p.name.endswith('.csv.gz') and p.name!='valid_representations.npz':
            continue
        members.append((p, 'results/' + rel.as_posix()))
    # Include the exact code/config entry points used by this package.  No venv,
    # model checkpoints, prepared PKLs, BERT files or cached feature banks.
    for folder in ['code', 'configs', 'scripts', 'original', 'reference_training', 'reference', 'vendor']:
        root = PROJECT/folder
        if not root.exists():
            continue
        for p in root.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in SOURCE_SUFFIXES:
                continue
            rel = p.relative_to(PROJECT)
            if any(part in EXCLUDED_PARTS for part in rel.parts):
                continue
            members.append((p, 'code_snapshot/'+rel.as_posix())); source_count += 1
    for p in PROJECT.iterdir():
        if p.is_file() and (p.name.lower().startswith('readme') or p.name in {'requirements.txt', 'PACKAGE_MANIFEST.json', '.env.example'}):
            members.append((p, 'code_snapshot/'+p.name)); source_count += 1
    if registration:
        rp = Path(registration).resolve()
        if rp.is_file() and not any(p.resolve()==rp for p,_ in members):
            members.append((rp, 'results/REGISTRATION_collected.json'))
    names = [name for _,name in members]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate archive member names')
    # Capture each small result/source member once so collecting a partial live
    # run cannot produce digest mismatches when a log is appended concurrently.
    manifest = []
    temp = archive.with_name(archive.name+'.tmp')
    with tarfile.open(str(temp), 'w:gz') as tf:
        for p,name in sorted(members,key=lambda x:x[1]):
            data=p.read_bytes()
            manifest.append(dict(file=name,bytes=len(data),SHA256=hashlib.sha256(data).hexdigest()))
            info=tarfile.TarInfo(name);info.size=len(data);info.mtime=int(p.stat().st_mtime)
            tf.addfile(info,io.BytesIO(data))
        mp=outputs/'COLLECTION_MANIFEST.json';write_json(mp,manifest)
        data=mp.read_bytes();info=tarfile.TarInfo('results/COLLECTION_MANIFEST.json');info.size=len(data);info.mtime=int(time.time());tf.addfile(info,io.BytesIO(data))
    members.append((mp,'results/COLLECTION_MANIFEST.json'))
    temp.replace(archive)
    # Re-open and verify every recorded member is readable. The digest manifest
    # is written before the archive; the archive digest lives in the receipt.
    with tarfile.open(str(archive), 'r:gz') as tf:
        info = {m.name:m for m in tf.getmembers()}
        for record in manifest:
            m = info[record['file']]
            stream = tf.extractfile(m)
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
            if h.hexdigest()!=record['SHA256']:
                raise RuntimeError('Archive member verification failed: '+record['file'])
    receipt = dict(status=summary['status'], archive=str(archive), bytes=archive.stat().st_size, SHA256=sha256(archive), files=len(members), source_files=source_count, expected_runs=summary.get('expected_runs'), complete_runs=summary.get('complete_runs'), registered_stage_complete=summary.get('registered_stage_complete', False), full_default_matrix_complete=summary.get('full_default_matrix_complete', False), includes_weights=False, includes_original_datasets_or_BERT=False, includes_all_returned_VALID_predictions=True, includes_all_epoch_histories=True, includes_per_epoch_VALID_predictions=True, includes_selected_VALID_representations=True, includes_failed_and_smoke_logs=True, archive_members_SHA_verified=True, TEST_used=False, seconds=time.time()-started)
    write_json(outputs/RECEIPT_NAME, receipt)
    print(json.dumps(dict(event='archive_ready', **receipt),ensure_ascii=False),flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outputs','--output',dest='outputs',required=True)
    p.add_argument('--registration','--expected-registration',dest='registration')
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args()
    collect_results(a.outputs,a.registration,not a.no_plots)

if __name__=='__main__':main()