"""Verify completed artifacts and snapshot queue state without starting any jobs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def pin(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}


def verify(root, destination):
    if not __debug__:
        raise RuntimeError('Run this assert-based verifier without Python optimization')
    run = root / '2.snakemake_pipeline/outputs/reviewed_classification_20261207'
    preflight = json.loads((root / '0.allele_data_qc/outputs/metadata_provenance/runtime_baselines_review_20261207/real_fold_support.json').read_text())
    expected = {r['batch']: r for r in preflight['batches']}
    receipt_bytes = (run / 'run/queue_receipts.jsonl').read_bytes()
    receipts = [json.loads(line) for line in receipt_bytes.splitlines()]
    completed = {(r['batch'], r['phase']): r for r in receipts if r['event'] == 'job_completed'}
    verified = []
    features = {'CellCount', 'Intensity_GFP', 'Intensity_DNA', 'Intensity_AGP', 'Intensity_Mito', 'Intensity_Morph', 'Intensity_ALL'}
    for phase, summary_name in [('baselines', 'baseline_summary.json'), ('classification', 'classification_summary.json')]:
        for path in sorted((run / 'run' / phase).glob('*/' + summary_name)):
            summary = json.loads(path.read_text())
            key = (summary['batch'], phase)
            if key not in completed:
                continue
            assert pin(path)['sha256'] == completed[key]['summary_sha256']
            artifact_pins = {}
            for name, recorded in summary['artifacts'].items():
                artifact = path.parent / name
                observed = pin(artifact)
                assert observed == {k: recorded[k] for k in ['sha256', 'bytes']}, str(artifact)
                artifact_pins[name] = observed
            info = {'batch': summary['batch'], 'phase': phase, 'summary': pin(path), 'artifacts_checked': artifact_pins,
                    'metric_rows': summary['metric_rows']}
            if phase == 'baselines':
                metric = pd.read_csv(path.parent / 'metrics_baselines.csv')
                ledger = pd.read_csv(path.parent / 'fold_eligibility.csv', keep_default_na=False)
                assert set(metric.Metadata_Feature_Type) == set(ledger.Metadata_Feature_Type) == features
                assert set(ledger.status) <= {'completed', 'unsupported'}
                assert np.isfinite(metric.AUROC).all() and metric.AUROC.between(0, 1).all()
                assert len(metric) == summary['metric_rows']
                done = ledger.loc[ledger.status.eq('completed')]
                keys = ['Classifier_ID', 'Metadata_Feature_Type']
                assert Counter(map(tuple, done[keys].values)) == Counter(map(tuple, metric[keys].values))
                first = None
                for _, frame in ledger.groupby('Metadata_Feature_Type'):
                    attempts = Counter(map(tuple, frame[['comparison', 'fold', 'Metadata_Control', 'status', 'reason']].values))
                    if first is None: first = attempts
                    assert attempts == first
                    assert sum(frame.status.eq('completed')) == expected[summary['batch']]['supported_folds']
                    reasons = Counter(frame.loc[frame.status.eq('unsupported'), 'reason'])
                    assert dict(reasons) == expected[summary['batch']]['unsupported_reasons']
                info['supported_folds_per_feature'] = expected[summary['batch']]['supported_folds']
                info['unsupported_folds_per_feature'] = expected[summary['batch']]['unsupported_reasons']
                info['eligibility_reconciled'] = True
            else:
                for suffix, count in summary['metric_rows'].items():
                    file = 'metrics.csv' if suffix == 'standard' else f'metrics{suffix}.csv'
                    metric = pd.read_csv(path.parent / file)
                    assert len(metric) == count and count > 0
                    assert np.isfinite(metric.AUROC).all() and metric.AUROC.between(0, 1).all()
                info['comparison_coverage_review'] = 'still_required_legacy_handlers_can_skip_comparisons'
            verified.append(info)
    assert {(x['batch'], x['phase']) for x in verified} == set(completed)
    completions = []
    prov = run / 'source_final/2.snakemake_pipeline/outputs/launch_provenance'
    for path in sorted(prov.glob('*/*/completion.json')):
        data = json.loads(path.read_text())
        assert data['command_exit_code'] == 0 and data['changed_inputs'] == []
        completions.append({'path': str(path.relative_to(root)), **data})
    old = root / '2.snakemake_pipeline/outputs/wt_role_refresh_20261206'
    exits = {str(n): json.loads((old / f'batch{n}_exit.json').read_text()) for n in [13, 14]}
    old_completions = []
    for path in sorted((old / 'workspace/2.snakemake_pipeline/outputs/launch_provenance').glob('*/*/completion.json')):
        data = json.loads(path.read_text())
        assert data['command_exit_code'] == 0 and data['changed_inputs'] == []
        old_completions.append({'path': str(path.relative_to(root)), **data})
    result = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'verifier_sha256': pin(Path(__file__))['sha256'],
              'verified_completed_summaries': verified,
              'provenance_completions': completions, 'older_refresh_exit_receipts': exits,
              'older_refresh_provenance_completions': old_completions,
              'queue_snapshot_sha256': hashlib.sha256(receipt_bytes).hexdigest(), 'queue_events': receipts,
              'limitations': ['Snapshot only; the queue can advance while this audit runs.',
                  'These outputs use pre-handoff metadata and frozen source 040fd229, not the new GBA canonical grouping.',
                  'Artifact integrity, finite AUROCs and baseline fold reconciliation do not establish numerical or hit-call equivalence.',
                  'Old B13/B14 receipts confirm successful exits/input checks, not independent validation of every older output.',
                  'No downstream notebooks, model training, retries, overwrites or S3 writes were performed by this verifier.']}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True); handle.write('\n')
    print(json.dumps({'checked_utc': result['checked_utc'], 'verified': [(x['batch'],x['phase']) for x in verified], 'old_exits': exits}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    verify(args.root.resolve(), args.destination.resolve())
