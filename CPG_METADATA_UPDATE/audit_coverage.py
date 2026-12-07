"""Read-only, bidirectional cohort audit. Never modify reports or infer genotype aliases."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import pandas as pd
from prepare_handoff import PM, canonical_case, table

GROUP = {7: '2024_01_Batch_7-8', 8: '2024_01_Batch_7-8', 11: '2024_12_Batch_11-12', 12: '2024_12_Batch_11-12',
         13: '2025_01_Batch_13-14', 14: '2025_01_Batch_13-14', 15: '2025_03_Batch_15-16', 16: '2025_03_Batch_15-16',
         18: '2025_06_Batch_18-19', 19: '2025_06_Batch_18-19', 20: '2026_01_Batch_20-21', 21: '2026_01_Batch_20-21'}


def canonical_report(name):
    # Previously approved typo, not a fuzzy match or residue-position substitution.
    return canonical_case('MVK_Thr243Ile' if name == 'MVK_Thr243IIe' else name)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'path': str(path), 'sha256': h.hexdigest(), 'bytes': path.stat().st_size}


def audit(root, source, unified_repo, feature_source):
    out = root / 'CPG_METADATA_UPDATE/coverage'
    out.mkdir(exist_ok=False)
    manifest = json.loads((root / 'CPG_METADATA_UPDATE/manifest.json').read_text())
    records, source_records, aliases = [], [], []
    for obj in manifest['objects']:
        if not obj['path'].endswith('.txt'):
            continue
        _, rows = table((root / obj['path']).read_bytes())
        _, before = table((root / 'CPG_METADATA_UPDATE/evidence/source_before' / Path(obj['path']).relative_to(PM)).read_bytes())
        for row in rows:
            records.append({**row, 'batch': obj['batch'], 'bio_batch': GROUP[obj['batch']], 'file': obj['path']})
        for row in before:
            source_records.append({**row, 'batch': obj['batch'], 'bio_batch': GROUP[obj['batch']]})
        aliases += [{'batch': obj['batch'], 'file': obj['path'], **change} for change in obj['source_cell_changes'] if change['column'] == 'gene_allele']
    metadata, before = pd.DataFrame(records), pd.DataFrame(source_records)
    variants = metadata.loc[metadata.node_type.eq('allele') & metadata.gene_allele.ne('')].copy()
    before_variants = before.loc[before.node_type.eq('allele') & before.gene_allele.ne('')].copy()
    before_variants['canonical'] = before_variants.gene_allele.map(canonical_report)
    before_keys = set(zip(before_variants.batch, before_variants.plate_map_name, before_variants.well_position, before_variants.canonical))
    after_keys = set(zip(variants.batch, variants.plate_map_name, variants.well_position, variants.gene_allele))
    if before_keys != after_keys or len(before_variants) != len(variants):
        raise ValueError('Cleanup lost or reassigned a variant-bearing well')
    pd.DataFrame(aliases).to_csv(out / 'case_aliases_by_well.csv', index=False)
    groups = {group: set(frame.gene_allele) for group, frame in variants.groupby('bio_batch')}
    identity_groups = {group: set(frame.gene_allele) for group, frame in metadata.groupby('bio_batch')}
    roles = metadata.groupby(['bio_batch', 'gene_allele']).node_type.agg(lambda x: '|'.join(sorted(set(x)))).to_dict()
    all_names = set(metadata.gene_allele) - {''}
    early = set(variants.loc[variants.batch.lt(18), 'gene_allele'])
    unified_path = unified_repo / 'data/processed/2.06-mt-int-unified-table/unified_slim.parquet'
    unified = pd.read_parquet(unified_path)
    u_names = set(unified.gene_variant.dropna())
    report_root = source / '3.downstream_analyses/outputs/2.classification_results'
    inputs = {'unified': digest(unified_path)}
    report_specs = [
        ('one_perc_csv', report_root / 'imaging_analyses_classification_summary_one_perc.csv', 'gene_variant', 'Metadata_Bio_Batch'),
        ('all_csv', report_root / 'imaging_analyses_classification_summary_all.csv', 'gene_variant', 'Metadata_Bio_Batch'),
        ('historical_794', unified_repo / 'data/external/imaging_phenotype_summary.tsv', 'gene_variant', 'Metadata_Bio_Batch'),
        ('batch20_21_separate', feature_source / '3.downstream_analyses/outputs/2.classification_results/2026_01_Batch_20-21/imaging_analyses_classification_summary.csv', 'allele_0', None),
    ]
    reports, checks, report_rows = {}, {}, []
    for name, path, allele_col, group_col in report_specs:
        frame = pd.read_csv(path, sep='\t' if path.suffix == '.tsv' else ',', low_memory=False)
        inputs[name] = digest(path)
        reports[name] = set(frame[allele_col].dropna())
        groups_present = set(frame[group_col].dropna()) if group_col else {GROUP[20]}
        exact_missing, alias_missing, positional_missing = [], [], []
        for index, row in frame.iterrows():
            allele = row[allele_col]; canonical = canonical_report(allele)
            group = row[group_col] if group_col else GROUP[20]
            exact = allele in all_names; covered = canonical in all_names
            in_group = canonical in identity_groups.get(group, set())
            if not exact: exact_missing.append(allele)
            if not covered: alias_missing.append(allele)
            if not in_group: positional_missing.append(allele)
            report_rows.append({'report': name, 'row': index + 2, 'bio_batch': group, 'reported_allele': allele,
                                'canonical_allele': canonical, 'exact_metadata_match': exact,
                                'documented_alias_metadata_match': covered, 'match_in_reported_batch_pair': in_group,
                                'metadata_roles_in_reported_batch_pair': roles.get((group, canonical), ''),
                                'exact_in_unified': allele in u_names, 'alias_in_unified': canonical in u_names})
        checks[name] = {'rows': len(frame), 'unique_raw_labels': len(reports[name]), 'groups_present': sorted(groups_present),
                        'missing_exact_in_metadata': sorted(set(exact_missing)),
                        'missing_after_documented_aliases': sorted(set(alias_missing)),
                        'missing_in_reported_batch_pair_after_aliases': sorted(set(positional_missing)),
                        'raw_labels_missing_unified': sorted(reports[name] - u_names)}
    pd.DataFrame(report_rows).to_csv(out / 'every_report_allele.csv', index=False)
    inventory = variants[['batch', 'bio_batch', 'file', 'well_position', 'symbol', 'gene_allele', 'node_type']].copy()
    inventory['exact_in_unified'] = inventory.gene_allele.isin(u_names)
    for name, labels in reports.items():
        inventory['exact_in_' + name] = inventory.gene_allele.isin(labels)
        inventory['alias_in_' + name] = inventory.gene_allele.isin({canonical_report(x) for x in labels})
    inventory.to_csv(out / 'every_metadata_variant_well.csv', index=False)
    metadata[['batch', 'bio_batch', 'file', 'well_position', 'symbol', 'gene_allele', 'node_type']].to_csv(out / 'all_metadata_wells_including_controls.csv', index=False)
    alias_groups = []
    for (batch, canonical), frame in before_variants.groupby(['batch', 'canonical']):
        labels = sorted(set(frame.gene_allele))
        if len(labels) > 1:
            alias_groups.append({'batch': int(batch), 'canonical': canonical, 'source_labels': labels,
                                 'wells': frame.well_position.tolist(), 'rows_preserved': len(frame)})
    measured = {}
    for field in ['img_pheno_score', 'img_misloc_score']:
        names = set(unified.loc[unified[field].notna(), 'gene_variant'])
        # Restrict to the table's declared one-percent measurement, not Lacoste-only results.
        measured[field] = {'count': len(names), 'missing_from_early_metadata': sorted(names - early)}
    summary = {
        'status': 'universal_membership_claim_fails_no_variant_wells_lost',
        'input_hashes': inputs,
        'unified_checkout': subprocess.check_output(['git', '-C', str(unified_repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'unified_worktree_status': subprocess.check_output(['git', '-C', str(unified_repo), 'status', '--short'], text=True),
        'unified_output_provenance': digest(unified_repo / 'data/processed/2.06-mt-int-unified-table/summary.json'),
        'metadata_rows': len(metadata), 'variant_well_rows_before': len(before_variants), 'variant_well_rows_after': len(variants),
        'lost_or_reassigned_variant_wells': [], 'distinct_early_variants': len(early),
        'early_variants_absent_from_unified': sorted(early - u_names),
        'early_variants_absent_from_unified_already_absent_before_cleanup': sorted(set(before_variants.loc[before_variants.batch.lt(18), 'canonical']) - u_names),
        'reports': checks, 'unified_measured_coverage': measured,
        'case_alias_collisions': alias_groups,
        'all_csv_missing_batch20_21_variants': sorted(groups[GROUP[20]] - {canonical_report(x) for x in reports['all_csv']}),
        'metadata_only_not_in_historical_report_after_aliases': {
            name: sorted((early if name in ['one_perc_csv', 'historical_794'] else set(variants.gene_allele)) - {canonical_report(x) for x in labels})
            for name, labels in reports.items() if name != 'batch20_21_separate'},
        'limitations': ['Wild-type references and technical controls are not expected in a variant-only unified catalog.',
                        'Raw platemaps include additional libraries and unmeasured variants; membership in a filtered analysis table is not a metadata retention rule.',
                        'Only amino-acid token case and the previously approved MVK_Thr243IIe typo are aliases here. No inferred isoform/position shifts.',
                        'Membership is not verification of physical clones, numeric scores, replicate support or hit calls.',
                        'Historical reports and unified payloads were read only. No allele was removed to force coverage.'],
    }
    (out / 'coverage.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    for name, pin in inputs.items():
        if digest(Path(pin['path'])) != pin:
            raise RuntimeError(f'Audit input changed: {name}')
    print(json.dumps({'early_variants': len(early), 'early_missing_unified': len(early-u_names),
                      'variant_well_rows_preserved': len(variants), 'reports': {k: {f: v[f] for f in ['rows', 'missing_after_documented_aliases', 'missing_in_reported_batch_pair_after_aliases']} for k,v in checks.items()},
                      'unified_measured_coverage': measured,
                      'batch20_21_missing_in_all': len(summary['all_csv_missing_batch20_21_variants'])}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--unified-repo', type=Path, required=True)
    parser.add_argument('--feature-source', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    audit(args.root.resolve(), args.source.resolve(), args.unified_repo.resolve(), args.feature_source.resolve())
