"""Prepare the exact metadata-only handoff. No AWS credentials or upload operations.

Run from the handoff worktree with the existing analysis repository's locked Pixi.
Sources and every pre-cleanup byte are retained; existing evidence is never overwritten.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
from urllib.request import urlopen
from urllib.error import HTTPError

BATCHES = (7, 8, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21)
DEPRECATED = {'aa_change', 'nt_change_cdna', 'ccsb_mutation_id', 'orf_id_wt', 'clone_ID', 'symbol_original'}
AMINO = {x.upper(): x for x in 'Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val Ter'.split()}
PREFIX = 'cpg0020-varchamp/broad/workspace/metadata/platemaps/'
PM = Path('2.snakemake_pipeline/inputs/metadata/platemaps')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(data, delimiter='\t'):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8')), delimiter=delimiter)
    fields, rows = reader.fieldnames, list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in r or None in r.values() for r in rows):
        raise ValueError('Invalid or ragged metadata table')
    return fields, rows


def canonical_case(name):
    match = re.fullmatch(r'(.+)_([A-Za-z]{3})([1-9][0-9]*)([A-Za-z]{3})', name)
    if match and match[2].upper() in AMINO and match[4].upper() in AMINO:
        return f'{match[1]}_{AMINO[match[2].upper()]}{match[3]}{AMINO[match[4].upper()]}'
    return name


def clean(data, number):
    fields, rows = table(data)
    removed = [c for c in fields if c.removeprefix('Metadata_') in DEPRECATED]
    keep = [c for c in fields if c not in removed]
    output, changes, unassigned = [], [], []
    for row in rows:
        if number in (20, 21) and not row['well_position']:
            allowed = {'plate_map_name', 'dest_plate', 'dest_well'}
            if (row['dest_plate'] not in {'PIGN_GREGOR_Y2H_P02', 'PIGN_GREGOR_Y2H_P03'}
                    or row['dest_well'] != 'F06' or any(v for k, v in row.items() if k not in allowed)):
                raise ValueError('Unrecognized unassigned source record; do not infer imaging coordinates')
            unassigned.append(row)
            continue
        new = {k: row[k] for k in keep}
        if number in (18, 19) and row['symbol'] == 'GBA':
            new['gene_allele'] = canonical_case(row['gene_allele'])
        if number in (15, 16):
            if new['imaging_plate_R2'] not in {'B16A1A2P1_R2', 'B16A1A2P1_R1'}:
                raise ValueError('Unexpected B16 paired-plate identifier')
            new['imaging_plate_R2'] = 'B16A1A2P1_R1'
        for k in keep:
            if row[k] != new[k]:
                reason = 'GBA amino-acid token case only' if k == 'gene_allele' else 'Align auxiliary B16 identifier with its filename and barcode map'
                changes.append({'well': row['well_position'], 'column': k, 'before': row[k], 'after': new[k], 'reason': reason})
        output.append(new)
    if unassigned and sorted((r['dest_plate'], r['dest_well']) for r in unassigned) != [('PIGN_GREGOR_Y2H_P02', 'F06'), ('PIGN_GREGOR_Y2H_P03', 'F06')]:
        raise ValueError('Unexpected placeholder count')
    wells = [r['well_position'] for r in output]
    if len(wells) != len(set(wells)) or any(not re.fullmatch(r'[A-P](0[1-9]|1[0-9]|2[0-4])', w) for w in wells):
        raise ValueError('Invalid or duplicate imaging well')
    for row in output:
        gene, allele, role = (row[k] for k in ['symbol', 'gene_allele', 'node_type'])
        if allele and gene and allele != gene and not allele.startswith(gene + '_'):
            raise ValueError('Gene/allele mismatch')
        if (gene and gene == allele and role == 'allele') or (role == 'disease_wt' and gene != allele):
            raise ValueError('Contradictory reference role')
    # Avoid incidental delimiter/line-ending changes in already-clean source files.
    if not removed and not changes and not unassigned:
        return data, removed, changes, unassigned
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=keep, delimiter='\t', lineterminator='\n')
    writer.writeheader(); writer.writerows(output)
    return stream.getvalue().encode(), removed, changes, unassigned


def semantic_diff(before, after, delimiter):
    old_fields, old = table(before, delimiter); new_fields, new = table(after, delimiter)
    key = 'well_position' if delimiter == '\t' else 'Assay_Plate_Barcode'
    def indexed(rows):
        result = {}
        for i, row in enumerate(rows):
            value = row[key] or f'__unassigned_row_{i}'
            if value in result:
                raise ValueError(f'Duplicate row key {value}')
            result[value] = row
        return result
    a, b = indexed(old), indexed(new)
    cells = [{'key': k, 'column': c, 'before': a[k][c], 'after': b[k][c]}
             for k in sorted(a.keys() & b.keys()) for c in old_fields if c in new_fields and a[k][c] != b[k][c]]
    return {'removed_columns': [c for c in old_fields if c not in new_fields],
            'added_columns': [c for c in new_fields if c not in old_fields], 'changed_retained_cells': cells,
            'removed_rows': [a[k] for k in a.keys() - b.keys()], 'added_rows': [b[k] for k in b.keys() - a.keys()],
            'row_order_changed': list(a) != list(b), 'before_rows': len(old), 'after_rows': len(new)}


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def prepare(source, feature_source, root):
    if git(root, 'branch', '--show-current') != 'metadata/cpg-maintainer-handoff-20261207':
        raise ValueError('Use only the dedicated metadata handoff branch')
    evidence = root / 'CPG_METADATA_UPDATE/evidence'
    evidence.mkdir(exist_ok=False)
    records = []
    source_commits = {str(p): git(p, 'rev-parse', 'HEAD') for p in [source, feature_source]}
    for n in BATCHES:
        repo = feature_source if n >= 20 else source
        directories = list((repo / PM).glob(f'*_Batch_{n}'))
        if len(directories) != 1:
            raise ValueError(f'Batch {n} source is missing/ambiguous')
        directory = directories[0]
        paths = [directory / 'barcode_platemap.csv', *sorted((directory / 'platemap').glob('*.txt'))]
        maps = {p.stem for p in paths if p.suffix == '.txt'}
        _, links = table(paths[0].read_bytes(), ',')
        if {r['Plate_Map_Name'] for r in links} != maps or len({r['Assay_Plate_Barcode'] for r in links}) != len(links):
            raise ValueError('Invalid barcode/platemap mapping')
        for path in paths:
            rel = path.relative_to(repo / PM); raw = path.read_bytes()
            # Bind the selected source byte-for-byte to its recorded Git revision.
            blob = subprocess.check_output(['git', '-C', str(repo), 'show', f'{source_commits[str(repo)]}:{PM / rel}'])
            if blob != raw:
                raise ValueError(f'Uncommitted source metadata: {path}')
            before = evidence / 'source_before' / rel
            before.parent.mkdir(parents=True, exist_ok=True); before.write_bytes(raw)
            proposed, removed, edits, unassigned = clean(raw, n) if path.suffix == '.txt' else (raw, [], [], [])
            target = root / PM / rel
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(proposed)
            record = {'batch': n, 'path': str(PM / rel), 's3_key': PREFIX + rel.as_posix(),
                      'source_commit': source_commits[str(repo)], 'source_sha256': sha(raw),
                      'proposed_sha256': sha(proposed), 'proposed_bytes': len(proposed),
                      'removed_source_columns': removed, 'source_cell_changes': edits, 'unassigned_source_rows': unassigned}
            url = 'https://cellpainting-gallery.s3.amazonaws.com/' + record['s3_key']
            try:
                with urlopen(url, timeout=60) as response:
                    remote = response.read(); headers = dict(response.headers.items())
                remote_path = evidence / 'remote_before' / rel
                remote_path.parent.mkdir(parents=True, exist_ok=True); remote_path.write_bytes(remote)
                record['remote'] = {'status': 'downloaded_anonymously', 'sha256': sha(remote), 'headers': headers, 'url': url}
                record['action'] = 'unchanged' if remote == proposed else 'replace_after_maintainer_approval'
                record['remote_diff'] = semantic_diff(remote, proposed, ',' if path.suffix == '.csv' else '\t')
            except HTTPError as error:
                if error.code not in [403, 404]:
                    raise
                record['remote'] = {'status': 'unavailable', 'http_status': error.code, 'url': url}
                record['action'] = 'hold_until_remote_state_verified'
            records.append(record)
    if len(records) != 34:
        raise ValueError('Unexpected target count')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'review_required_not_uploaded',
                'scope': list(BATCHES), 'source_commits': source_commits, 'objects': records,
                's3_writes': False, 'aws_credentials_used': False,
                'limitations': ['Current finalized USP10 labels are retained, not sequence-validated.',
                    'Case normalization merges seven duplicate GBA spellings per batch; all physical wells remain separate.',
                    'Universal membership in the unified and historical report cohorts is a separate audit and must not be assumed.']}
    (root / 'CPG_METADATA_UPDATE/manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'objects': len(records), 'actions': {k: sum(r['action'] == k for r in records) for k in sorted({r['action'] for r in records})}}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--feature-source', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    prepare(args.source.resolve(), args.feature_source.resolve(), args.root.resolve())
