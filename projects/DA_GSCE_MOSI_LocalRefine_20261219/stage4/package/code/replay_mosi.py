"""Frozen historical DA-GSCE MOSI VALID replay; no optimizer and no TEST access.

Missing old checkpoints are reported as unavailable and do not prevent fresh
paired baseline training. Any discovered checkpoint with an unregistered SHA,
incompatible state or discrepant full-VALID replay fails closed.
"""
import argparse, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import ROOT, read, write, sha, seed, move, runtime, event, score, write_csv, require
from resources import path_aliases, audit_bert
from data_cache import CachedDataset, collate_batch, audit_cache
from receiver_complete import CompleteReceiver
from modality_model import make_modality_receiver_class
from checkpoint_io import restore_checkpoint, state_sha

REFERENCE = ROOT / 'configs' / 'MOSI_REFERENCE_VALID.json'
PINS = ROOT / 'configs' / 'resource_pins.json'
SCOPE = 'accepted DA-GSCE five-slot 320-to-77 MOSI receiver; not full TEXT'


def checkpoint_candidates(seed_value, record, resource, pins):
    """Recognized paths may be aliased; SHA acceptance always remains exact."""
    values = []
    explicit = os.environ.get('MOSI_BASELINE_CHECKPOINT_' + str(seed_value))
    if explicit:
        values.append(('environment', explicit))
    reported = resource.get('baseline_checkpoints', {}).get(str(seed_value))
    if reported:
        value = reported.get('path') if isinstance(reported, dict) else reported
        if value:
            values.append(('resource_report', value))
    pinned = pins['baseline_checkpoints'][str(seed_value)]
    require(pinned.get('eligible_for_replay') is True, 'Pinned baseline is not replay eligible')
    registered = record['checkpoint_sources']
    require(pinned['expected_SHA256'] in {v['expected_SHA256'] for v in registered},
            'Reference/pinned historical checkpoint SHA conflict')
    values.append(('pinned_original', pinned['path']))
    values.extend((v['kind'], v['path']) for v in registered)
    complete_root = Path(os.environ.get('COMPLETE_MODEL_ROOT', '/root/DA_GSCE_CompleteModel_20261210'))
    values.append(('complete_model_alias', complete_root / 'outputs' / 'matrix' / 'MOSI' /
                   'default' / 'plain_concat' / ('seed_' + str(seed_value)) / 'best.pt'))
    retrain_root = Path(os.environ.get('FIVE_SLOT_RESULT_ROOT',
                         '/root/autodl-tmp/DA_GSCE_FiveSlotModalityRetrain_20261217_results'))
    values.append(('five_slot_result_alias', retrain_root / 'runs' / 'MOSI' / 'all_sources' /
                   ('seed_' + str(seed_value)) / 'best.pt'))
    seen = set()
    out = []
    for kind, value in values:
        for candidate in path_aliases(value):
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                out.append((kind, candidate))
    return out


def resolve_checkpoint(seed_value, reference, resource, pins):
    registered = {v['expected_SHA256']: v['kind'] for v in reference['checkpoint_sources']}
    checked = []
    for kind, candidate in checkpoint_candidates(seed_value, reference, resource, pins):
        if not candidate.is_file():
            checked.append({'kind': kind, 'path': str(candidate), 'status': 'missing'})
            continue
        actual = sha(candidate)
        # Never bypass an existing mismatched file to find a convenient later one.
        require(actual in registered,
                'Historical checkpoint SHA mismatch for seed %s: %s; actual=%s; expected one of %s' %
                (seed_value, candidate, actual, sorted(registered)))
        checked.append({'kind': kind, 'path': str(candidate), 'realpath': str(candidate.resolve()),
                        'SHA256': actual, 'registered_origin': registered[actual], 'status': 'matched'})
        return candidate.resolve(), actual, checked
    return None, None, checked


def predict_valid(model, loader, device, seed_value):
    """Exclude targets/IDs from the forward dictionary; score afterwards on CPU."""
    rows = []
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            inference = {k: v for k, v in batch.items()
                         if k not in ('y', 'unimodal_y', 'ids', 'raw_text', 'indices')}
            require('y' not in inference and 'ids' not in inference, 'Forward contains target/ID')
            out = model(move(inference, device))
            pred = out['prediction'].detach().float().cpu().numpy().reshape(-1)
            require(np.isfinite(pred).all(), 'Nonfinite historical replay score')
            require(len(pred) == len(batch['ids']), 'Replay batch size mismatch')
            for i, identity in enumerate(batch['ids']):
                target = float(batch['y'][i])
                value = float(pred[i])
                rows.append({'id': str(identity), 'source_id': str(identity).split('$_$')[0],
                             'y': target, 'prediction': value, 'absolute_error': abs(value-target)})
            if batch_index == 0 or (batch_index+1) % 25 == 0:
                event('historical_replay_progress', seed=seed_value, rows_done=len(rows), N=229)
    require(len(rows) == 229 and len({x['id'] for x in rows}) == 229,
            'Historical replay must include all 229 unique VALID segments')
    return rows


def verify_reference_rows(rows, reference):
    expected = reference['rows']
    require(len(expected) == len(rows) == 229, 'Reference VALID count differs')
    require([x['id'] for x in rows] == [x['id'] for x in expected],
            'VALID ID/order differs from accepted reference')
    labels = np.asarray([x['y'] for x in rows], dtype=np.float64)
    reference_labels = np.asarray([x['y'] for x in expected], dtype=np.float64)
    require(np.array_equal(labels, reference_labels), 'VALID label version differs')
    prediction_gap = float(np.max(np.abs(np.asarray([x['prediction'] for x in rows]) -
                                         np.asarray([x['prediction'] for x in expected]))))
    actual = score(labels, [x['prediction'] for x in rows], 'MOSI')
    actual['Acc7'] = float(np.mean(np.rint(np.clip(labels, -3, 3)) ==
                                   np.rint(np.clip([x['prediction'] for x in rows], -3, 3))))
    expected_metrics = reference['metrics']
    require(actual['Corr'] is not None, 'Historical replay has undefined correlation')
    return actual, {'MAE': abs(actual['MAE']-expected_metrics['MAE']),
                    'Corr': abs(actual['Corr']-expected_metrics['Corr']),
                    'prediction_max_abs': prediction_gap}


def main(args):
    started = time.perf_counter()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    require(args.batch_size > 0 and args.cpu_threads > 0, 'Batch size/CPU threads must be positive')
    require(len(args.seeds) == len(set(args.seeds)), 'Duplicate replay seeds')
    rt = runtime(args.cpu_threads)
    require(torch.__version__.startswith('1.9.'), 'Use the existing Torch1.9 environment')
    require(not args.device.startswith('cuda') or torch.cuda.is_available(), 'CUDA unavailable')
    resources = read(args.resources)
    require(resources.get('status') == 'ready_for_real_smoke',
            'Replay requires passed resolved_resources.json from real asset preflight')
    require('MOSI' in resources['datasets'], 'No MOSI resource registration')
    resource = resources['datasets']['MOSI']
    pins = read(PINS)['datasets']['MOSI']
    reference = read(REFERENCE)
    require(reference['dataset'] == 'MOSI' and reference['VALID_N'] == 229 and
            reference['TEST_used'] is False, 'Wrong replay reference scope')
    jobs = []
    for seed_value in args.seeds:
        record = reference['seeds'][str(seed_value)]
        path, checkpoint_sha, checked = resolve_checkpoint(seed_value, record, resource, pins)
        jobs.append({'seed': seed_value, 'path': path, 'SHA256': checkpoint_sha,
                     'checked': checked, 'reference': record})
    report = {'schema': 'DA_GSCE_MOSI_frozen_VALID_replay_v1', 'status': 'running',
              'scope': SCOPE, 'runtime': rt, 'reference_SHA256': sha(REFERENCE),
              'resources_SHA256': sha(args.resources), 'seeds_requested': args.seeds,
              'training_performed': False, 'optimizer_created': False, 'TEST_used': False,
              'TEST_arrays_materialized': False, 'labels_or_ids_passed_to_model': False,
              'records': [], 'errors': []}
    write(outdir/'REPLAY_STATUS.json', report)
    available = [j for j in jobs if j['path'] is not None]
    if available:
        cache = Path(resource['cache']['path'])
        require(sha(cache/'manifest.json') == pins['cache_manifest_SHA256'],
                'MOSI cache manifest differs from accepted replay input')
        cache_audit = audit_cache(cache, 'MOSI', True)
        bert = resource['bert']['directory']
        bert_audit = audit_bert(bert, 'MOSI', read(PINS))
        report['cache_audit'] = cache_audit
        report['BERT_audit'] = bert_audit
        valid = CachedDataset(cache, 'valid', 'MOSI')
        loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_batch)
    for job in jobs:
        seed_value = job['seed']
        if job['path'] is None:
            row = {'seed': seed_value, 'status': 'replay_unavailable',
                   'reason': 'No matching historical checkpoint file found',
                   'candidates_checked': job['checked'], 'training_blocked': False,
                   'next_action': 'Train a fresh matched baseline under the registered protocol'}
            report['records'].append(row)
            event('historical_replay_unavailable', **row)
            continue
        event('historical_replay_started', seed=seed_value, checkpoint=str(job['path']))
        seed(seed_value)
        cls = make_modality_receiver_class(CompleteReceiver)
        model = cls(bert, dataset='MOSI', arm='plain_concat', head_width=128,
                    modality_variant='all_sources', gradient_checkpointing=True)
        require(model.blackbox[0].in_features == 320 and model.blackbox[0].out_features == 77,
                'Historical replay receiver/head contract changed')
        require(model.config.get('bert_injected') is False, 'Replay requires real pretrained BERT')
        restoration = restore_checkpoint(model, job['path'], bert_dir=bert)
        expected_state = job['reference']['full_state_SHA256']
        require(restoration['full_state_SHA256'] == expected_state,
                'Historical full model state differs from accepted reference')
        model.to(args.device)
        model.eval()
        before = state_sha(model.state_dict())
        rows = predict_valid(model, loader, args.device, seed_value)
        after = state_sha(model.state_dict())
        require(before == after == expected_state, 'Replay changed model tensors')
        metrics, gaps = verify_reference_rows(rows, job['reference'])
        for key, tolerance in reference['tolerances'].items():
            require(gaps[key] <= tolerance,
                    'Historical replay %s gap %.12g exceeds %.12g for seed %s' %
                    (key, gaps[key], tolerance, seed_value))
        folder = outdir/('seed_'+str(seed_value))
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder/'valid_predictions.csv', rows)
        row = {'seed': seed_value, 'status': 'passed', 'N': len(rows),
               'checkpoint': str(job['path']), 'checkpoint_SHA256': job['SHA256'],
               'full_state_SHA256': before, 'state_after_SHA256': after,
               'metrics': metrics, 'reference_metrics': job['reference']['metrics'],
               'absolute_gaps': gaps, 'tolerances': reference['tolerances'],
               'candidates_checked': job['checked'], 'restoration': restoration,
               'predictions_file': str(folder/'valid_predictions.csv'),
               'predictions_SHA256': sha(folder/'valid_predictions.csv'),
               'training_performed': False, 'TEST_used': False}
        write(folder/'REPLAY.json', row)
        report['records'].append(row)
        write(outdir/'REPLAY_STATUS.json', report)
        event('historical_replay_passed', seed=seed_value, VALID=metrics, absolute_gaps=gaps)
        del model
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
    passed = sum(x['status'] == 'passed' for x in report['records'])
    missing = sum(x['status'] == 'replay_unavailable' for x in report['records'])
    report.update(status='completed' if missing == 0 else
                  ('replay_unavailable' if passed == 0 else 'partial_unavailable'),
                  checkpoints_replayed=passed, checkpoints_unavailable=missing,
                  fresh_paired_baseline_training_blocked=False,
                  seconds=time.perf_counter()-started)
    write(outdir/'REPLAY_STATUS.json', report)
    event('historical_replay_complete', status=report['status'],
          checkpoints_replayed=passed, checkpoints_unavailable=missing,
          TEST_used=False, training_performed=False)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resources', required=True)
    p.add_argument('--out', required=True, help='Replay report directory; never contains copied checkpoints')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seeds', nargs='+', type=int, choices=[2026, 2027, 2028], default=[2026, 2027, 2028])
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--cpu-threads', type=int, default=4)
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    try:
        main(args)
    except Exception as error:
        folder = Path(args.out).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        report = {'schema': 'DA_GSCE_MOSI_frozen_VALID_replay_v1', 'status': 'failed',
                  'scope': SCOPE, 'training_performed': False, 'TEST_used': False,
                  'error': repr(error), 'traceback': traceback.format_exc()}
        write(folder/'REPLAY_STATUS.json', report)
        event('historical_replay_failed', error=repr(error), TEST_used=False)
        raise
