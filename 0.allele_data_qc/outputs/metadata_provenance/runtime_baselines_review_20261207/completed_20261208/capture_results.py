"""Archive compact completed results and bind them to actual launch/source/input pins.

Run verify_run_status.py and verify_input_pins.py first. No fits, workflow runs,
source-data modifications, or replacement of existing evidence are performed.
"""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from verify_run_status import pin

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
SOURCE = '040fd2290d2f3f8a6a01350f349993dea51f747a'
OLD_RUNTIME = '393be1570f2ebec34e63df9ac99b5c303f7effa9'
KEYS = ['Classifier_ID', 'Metadata_Feature_Type', 'Plate', 'well_0', 'well_1', 'allele_0', 'allele_1', 'Metadata_Control']


def git(*args, root=ROOT):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def archive(source, destination, compressed=False):
    data = source.read_bytes()
    assert len(data) < 25 * 1024 * 1024, f'Not a compact result: {source}'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        if compressed:
            with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as zipped:
                zipped.write(data)
        else:
            stream.write(data)
    restored = gzip.decompress(destination.read_bytes()) if compressed else destination.read_bytes()
    assert restored == data
    return {'original': str(source.resolve()), 'original_sha256': hashlib.sha256(data).hexdigest(),
            'original_bytes': len(data), 'archived': str(destination.relative_to(OUT)), **pin(destination)}


def save(name, value):
    with (OUT / name).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def inventory(root):
    branches = []
    for line in git('for-each-ref', '--format=%(refname:short) %(objectname)', 'refs/heads', root=root).splitlines():
        branch, head = line.split()
        branches.append({'branch': branch, 'head': head,
                         'unpublished_commits': int(git('rev-list', '--count', head, '--not', '--remotes=origin', root=root)),
                         'remote_refs_containing_head': git('for-each-ref', '--contains', head, '--format=%(refname:short)', 'refs/remotes/origin', root=root).splitlines()})
    worktrees = []
    for block in git('worktree', 'list', '--porcelain', root=root).split('\n\n'):
        values = dict(line.split(' ', 1) if ' ' in line else (line, True) for line in block.splitlines())
        path = Path(values['worktree'])
        worktrees.append({'path': str(path), 'head': values['HEAD'], 'detached': 'detached' in values,
                          'unpublished_commits': int(git('rev-list', '--count', values['HEAD'], '--not', '--remotes=origin', root=root)),
                          'tracked_status': git('status', '--porcelain', '--untracked-files=no', root=path)})
    return {'root': str(root), 'remote_heads': git('ls-remote', '--heads', 'origin', root=root),
            'branches': branches, 'worktrees': worktrees}


def launch_records(base, label, runtime_commit, plan):
    records, saved = [], []
    for launch_path in sorted(base.glob('*/*/launch.json')):
        launch = json.loads(launch_path.read_text())
        completion_path = launch_path.with_name('completion.json')
        completion = json.loads(completion_path.read_text())
        for path in (launch_path, completion_path):
            assert pin(path)['sha256'] == path.with_suffix(path.suffix + '.sha256').read_text().split()[0]
            saved.append(archive(path, OUT / 'launches' / label / launch_path.parent.parent.name / launch_path.parent.name / path.name))
        assert completion['command_exit_code'] == 0 and completion['changed_inputs'] == []
        snapshots = []
        for item in launch['files']:
            if item['kind'] == 'data':
                continue
            snapshot = launch_path.parent / item['snapshot']
            assert pin(snapshot) == {k: item[k] for k in ('sha256', 'bytes')}
            relative = Path(item['snapshot']).relative_to('snapshots').as_posix()
            blob = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{runtime_commit}:{relative}'])
            assert hashlib.sha256(blob).hexdigest() == item['sha256'], (runtime_commit, relative)
            snapshots.append({'path': relative, 'sha256': item['sha256']})
        phase = 'baselines' if any('classify_baselines.py' in x for x in launch['command']) else 'classification'
        if label == 'reviewed':
            assert launch['git_commit'] == runtime_commit == SOURCE and launch['execution_inputs_match_commit']
            expected = next(j['inputs'] for j in plan['jobs'] if j['batch'] == launch['batch'])
            data = [x for x in launch['files'] if x['kind'] == 'data']
            assert {x['path']: x['sha256'] for x in data} == {x['path']: x['sha256'] for x in expected}
            started = next(x for x in QUEUE if x['event'] == 'job_started' and x['batch'] == launch['batch'] and x['phase'] == phase)
            assert launch['command'] == started['command'][8:]
        else:
            phase = 'full_pipeline' if launch['command'][0] == 'snakemake' else 'control_gfp'
        records.append({'batch': launch['batch'], 'phase': phase, 'observed_launch_head': launch['git_commit'],
                        'runtime_snapshot_commit': runtime_commit, 'launch': str(launch_path.relative_to(ROOT)),
                        'launch_sha256': pin(launch_path)['sha256'], 'completion_sha256': pin(completion_path)['sha256'],
                        'source_snapshots_verified_against_commit': snapshots,
                        'data_pins': [x for x in launch['files'] if x['kind'] == 'data'],
                        'completion': completion})
    return records, saved


def capture():
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    run = ROOT / '2.snakemake_pipeline/outputs/reviewed_classification_20261207'
    plan_path = OUT.parent / 'run_plan.json'
    plan = json.loads(plan_path.read_text())
    verified = json.loads((OUT / 'artifact_verification.json').read_text())
    inputs = json.loads((OUT / 'input_verification.json').read_text())
    assert inputs['execution_source_commit'] == plan['source_commit'] == SOURCE
    assert inputs['plan_sha256'] == pin(plan_path)['sha256']
    assert verified['verifier_sha256'] == pin(OUT / 'verify_run_status.py')['sha256']
    global QUEUE
    QUEUE = [json.loads(line) for line in (run / 'run/queue_receipts.jsonl').read_text().splitlines()]
    assert verified['queue_snapshot_sha256'] == pin(run / 'run/queue_receipts.jsonl')['sha256']
    assert QUEUE[-1]['event'] == 'all_commands_completed'
    expected = {(j['batch'], phase) for j in plan['jobs'] for phase in ('baselines', 'classification')}
    assert {(r['batch'], r['phase']) for r in QUEUE if r['event'] == 'job_completed'} == expected
    assert {(r['batch'], r['phase']) for r in verified['verified_completed_summaries']} == expected
    assert len(verified['verified_completed_summaries']) == len(expected) == 20
    archived = [archive(run / 'run/queue_receipts.jsonl', OUT / 'queue_final.jsonl'),
                archive(run / 'queue.log', OUT / 'logs/queue.log.gz', True)]
    launches, saved = launch_records(run / 'source_final/2.snakemake_pipeline/outputs/launch_provenance', 'reviewed', SOURCE, plan)
    archived.extend(saved)
    assert len(launches) == 20 and {(x['batch'], x['phase']) for x in launches} == expected
    artifacts, jobs, coverage, gap_rows, log_errors = [], [], [], [], []
    baseline_rows = standard_rows = 0
    for phase, filename in [('baselines', 'baseline_summary.json'), ('classification', 'classification_summary.json')]:
        for summary_path in sorted((run / 'run' / phase).glob('*/' + filename)):
            summary = json.loads(summary_path.read_text()); batch = summary['batch']
            completed = next(r for r in QUEUE if r['event'] == 'job_completed' and (r['batch'], r['phase']) == (batch, phase))
            assert pin(summary_path)['sha256'] == completed['summary_sha256']
            archived.append(archive(summary_path, OUT / 'summaries' / phase / batch / filename))
            check = next(r for r in verified['verified_completed_summaries'] if (r['batch'], r['phase']) == (batch, phase))
            for name, item in summary['artifacts'].items():
                assert Path(name).name == name
                assert check['artifacts_checked'][name] == {k: item[k] for k in ('sha256', 'bytes')}
                artifacts.append({'batch': batch, 'phase': phase, 'path': str((summary_path.parent / name).resolve()),
                                  'sha256': item['sha256'], 'bytes': item['bytes'], 'execution_source_commit': SOURCE})
                if name.startswith('metrics') or name == 'fold_eligibility.csv' or name == 'auroc_baselines.csv' or name.endswith('.log'):
                    dest = OUT / 'results' / phase / batch / (name if name == 'auroc_baselines.csv' else name + '.gz')
                    entry = archive(summary_path.parent / name, dest, name != 'auroc_baselines.csv')
                    assert entry['original_sha256'] == item['sha256']
                    archived.append(entry)
                    if name.endswith('.log'):
                        for number, line in enumerate((summary_path.parent / name).read_text(errors='replace').splitlines(), 1):
                            if ' error:' in line or 'Traceback (most recent call last)' in line:
                                log_errors.append({'batch': batch, 'phase': phase, 'line': number, 'text': line})
            jobs.append({'batch': batch, 'phase': phase, 'source_commit': SOURCE, 'completed_utc': completed['utc'],
                         'summary_sha256': completed['summary_sha256'], 'metric_rows': summary['metric_rows']})
            if phase == 'baselines':
                baseline_rows += summary['metric_rows']
                continue
            for name in ('metrics.csv', 'metrics_gfp_adj.csv', 'metrics_control_gfp_adj.csv'):
                new_path = summary_path.parent / name
                old_path = ROOT / '2.snakemake_pipeline/outputs/classification_analyses' / batch / 'profiles_tcdropped_filtered_var_mad_outlier_featselect_filtcells' / name
                new = pd.read_csv(new_path, keep_default_na=False); old = pd.read_csv(old_path, keep_default_na=False)
                a = Counter(new[KEYS].itertuples(index=False, name=None)); b = Counter(old[KEYS].itertuples(index=False, name=None))
                assert a == b, (batch, name, 'Historical comparison coverage changed')
                coverage.append({'batch': batch, 'file': name, 'rows': len(new), 'comparison_keys_equal': True,
                                 'historical_path': str(old_path), 'historical_pin': pin(old_path), 'current_pin': pin(new_path)})
                standard_rows += len(new)
            new = pd.read_csv(summary_path.parent / 'metrics.csv', keep_default_na=False)
            baseline = pd.read_csv(run / 'run/baselines' / batch / 'metrics_baselines.csv', keep_default_na=False)
            baseline = baseline.loc[baseline.Metadata_Feature_Type.eq('CellCount')]
            common = [k for k in KEYS if k != 'Metadata_Feature_Type']
            current_keys = set(new[common].itertuples(index=False, name=None))
            for row in baseline.to_dict('records'):
                if tuple(row[k] for k in common) not in current_keys:
                    gap_rows.append({'batch': batch, **{k: row[k] for k in common}})
    assert len(artifacts) == 220 and len(coverage) == 30
    assert Counter(r['batch'] for r in gap_rows) == Counter({'2025_01_27_Batch_13': 16, '2025_01_28_Batch_14': 16, '2025_03_17_Batch_15': 3})
    old_root = ROOT / '2.snakemake_pipeline/outputs/wt_role_refresh_20261206'
    old_launches, saved = launch_records(old_root / 'workspace/2.snakemake_pipeline/outputs/launch_provenance', 'earlier_refresh', OLD_RUNTIME, plan)
    archived.extend(saved); assert len(old_launches) == 4
    old_artifacts = []
    for directory in ('classification_results', 'classification_analyses'):
        for path in sorted((old_root / 'workspace/2.snakemake_pipeline/outputs' / directory).rglob('*')):
            if path.is_file():
                old_artifacts.append({'path': str(path), **pin(path), 'runtime_snapshot_commit': OLD_RUNTIME,
                                      'adopted_as_current_classification': False})
                if path.name.startswith('metrics') and path.suffix == '.csv':
                    archived.append(archive(path, OUT / 'earlier_refresh_metrics' / path.parent.parent.name / (path.name + '.gz'), True))
    for batch in (13, 14):
        archived.append(archive(old_root / f'batch{batch}_exit.json', OUT / f'earlier_batch{batch}_exit.json'))
    profile_review = json.loads((OUT.parent / 'profile_verification.json').read_text())
    old_profiles = []
    for batch in profile_review['batches']:
        for item in batch['profiles']:
            observed = next((p for p in inputs['verified_inputs'] if p['path'] == item['path']), None)
            actual = {k: observed[k] for k in ('sha256', 'bytes')} if observed else pin(Path(item['path']))
            assert actual == {k: item[k] for k in ('sha256', 'bytes')}
            old_profiles.append({'path': item['path'], **actual, 'adopted': not item['stage'].endswith('featselect_filtcells')})
    save('git_inventory.json', {'checked_utc': datetime.now(timezone.utc).isoformat(), 'repositories': [inventory(ROOT), inventory(ROOT.parent / 'varchamp_imaging')],
                              'note': 'Inventory before this results commit. Local main diverges, but all its commits are already published on provenance/metadata-refresh. Worktree and branch counts are not counts of unpublished work.'})
    save('standard_coverage.json', {'historical_comparison_coverage': coverage, 'baseline_folds_absent_from_standard': gap_rows,
                                   'limitations': 'Matching historical coverage does not prove complete theoretical coverage. Standard legacy handlers still catch errors. Use matched folds for baseline comparisons; no numerical/hit-call equivalence claimed.'})
    save('logged_errors.json', {'entries': log_errors, 'decoding': 'UTF-8 with replacement for scanning only; compressed log archives preserve every original byte.', 'interpretation': 'Existing standard handlers log skipped/failed comparisons despite exit zero; preserved, not silently fixed or rerun.'})
    save('result_manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'execution_source_commit': SOURCE,
                                'plan': {'path': str(plan_path), **pin(plan_path)}, 'queue_finished_utc': QUEUE[-1]['utc'],
                                'jobs': jobs, 'launches': launches, 'external_artifacts': artifacts, 'archived_files': archived,
                                'earlier_refresh': {'launches': old_launches, 'artifacts': old_artifacts, 'profiles': old_profiles},
                                'baseline_metric_rows': baseline_rows, 'standard_gfp_control_metric_rows': standard_rows,
                                'all_20_commands_completed': True, 'artifact_integrity_verified': True,
                                'status': 'completed_and_pinned_with_coverage_limitations',
                                'limitations': ['These runs use pre-handoff metadata and source 040fd229, not current CPG or metadata-only PR9.',
                                               '35 supported baseline folds are absent from standard results (B13:16, B14:16, B15:3); historical standard comparison keys are otherwise identical.',
                                               'Compressed exports are byte-exact copies, not new analyses or hit calls.',
                                               'Large predictions, feature importance and profiles remain external; Git hashes are not an off-site backup.',
                                               'Older B13/B14 launch HEADs are recorded separately from canonical runtime 393be15; original cached-profile preprocessing helper lineage remains incompletely attested.',
                                               'No downstream notebooks, model training, metadata sync, S3 writes, branch cleanup or merges were performed.']})
    print(json.dumps({'jobs': len(jobs), 'artifacts': len(artifacts), 'archived_files': len(archived),
                      'archive_bytes': sum(x['bytes'] for x in archived), 'baseline_rows': baseline_rows,
                      'standard_gfp_control_rows': standard_rows, 'baseline_standard_fold_gap': len(gap_rows)}, indent=2))


if __name__ == '__main__':
    capture()
