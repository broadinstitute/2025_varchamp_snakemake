"""Read-only metadata projection audit; no pipeline jobs or metadata rewrites."""
import csv, json, hashlib, re, subprocess, sys
from pathlib import Path
from collections import Counter
import polars as pl
import pyarrow.parquet as pq
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT/'0.allele_data_qc/scripts'))
from validate_metadata import validate, row_issues
out = ROOT/'0.allele_data_qc/outputs/metadata_provenance/upstream_roles_audit_20261206'
out.mkdir(exist_ok=False)
sha = lambda data: hashlib.sha256(data).hexdigest()
report = {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), 'validation':validate(), 'all_platemaps':[], 'profiles':[]}
assert report['validation']['status']=='no_blockers_in_checked_rules'
pm=ROOT/'2.snakemake_pipeline/inputs/metadata/platemaps'
for directory in sorted(pm.iterdir()):
 if not directory.is_dir():continue
 rows=[]
 for p in sorted((directory/'platemap').glob('*.txt')):
  with p.open() as f:rows.extend(dict(r,file=str(p.relative_to(ROOT))) for r in csv.DictReader(f,delimiter='\t'))
 findings=[]
 for row in rows:
  for severity,rule,detail in row_issues({k:v for k,v in row.items() if k not in {'aa_change','nt_change_cdna','ccsb_mutation_id','orf_id_wt','clone_ID','symbol_original'}}):
   findings.append({'rule':rule,'severity':severity,'detail':detail,'row':row})
 report['all_platemaps'].append({'batch':directory.name,'rows':len(rows),'findings':findings})
cols=['Metadata_Plate','Metadata_Well','Metadata_symbol','Metadata_gene_allele','Metadata_node_type']
stages=['profiles','profiles_tcdropped_filtered_var_mad_outlier','profiles_tcdropped_filtered_var_mad_outlier_featselect_filtcells']
for batch in report['validation']['batches']:
 batch=batch['batch']
 cfg=json.loads((ROOT/'2.snakemake_pipeline/inputs/configs'/f'{batch}.json').read_text())
 with (pm/batch/'barcode_platemap.csv').open() as f:barcodes={r['Assay_Plate_Barcode']:r['Plate_Map_Name'] for r in csv.DictReader(f)}
 metadata={}
 for p in (pm/batch/'platemap').glob('*.txt'):
  with p.open() as f:metadata.update({(p.stem,r['well_position']):r for r in csv.DictReader(f,delimiter='\t')})
 for stage in stages:
  p=ROOT/'2.snakemake_pipeline/outputs/batch_profiles'/batch/f'{stage}.parquet'
  schema=pq.read_schema(p).names
  grouped=pl.scan_parquet(p).group_by(cols).agg(pl.len().alias('cells')).collect().sort(cols)
  target=out/f'{batch}_{stage}_metadata.json'
  target.write_text(json.dumps(grouped.to_dicts(),indent=2)+'\n')
  bare=[];mismatches=[];missing=[];role_diffs=[]
  for row in grouped.to_dicts():
   symbol,allele,node=(row[c] for c in cols[2:])
   expected=metadata.get((barcodes.get(row['Metadata_Plate']),row['Metadata_Well']))
   if expected is None:missing.append(row);continue
   if (symbol or '')!=expected['symbol'] or (allele or '')!=expected['gene_allele']:mismatches.append(row)
   if symbol and symbol==allele and node=='allele':bare.append(row)
   if symbol:
    effective='disease_wt' if symbol==allele else 'allele'
    for kind in ('TC','PC','NC','cPC'):
     if allele in cfg[kind]:effective=kind
    if effective!=node:role_diffs.append(dict(row,effective_role=effective))
  entry={'batch':batch,'stage':stage,'rows':int(grouped['cells'].sum()),'wells':len(grouped),'projection_path':target.name,'projection_sha256':sha(target.read_bytes()),'file_bytes':p.stat().st_size,'file_mtime_ns':p.stat().st_mtime_ns,'full_parquet_sha256_checked':False,'has_deprecated_orf': 'Metadata_orf_id_wt' in schema,'bare_wt_marked_allele':bare,'identity_mismatch_count':len(mismatches),'unmapped_count':len(missing),'role_difference_count':len(role_diffs),'role_differences':role_diffs}
  report['profiles'].append(entry)
  print(batch,stage,'cells',entry['rows'],'bare WT misroles',len(bare),'identity mismatch',len(mismatches),'unmapped',len(missing),'role diffs',len(role_diffs),flush=True)
# The late-filter role correction predates these commits.
old=subprocess.check_output(['git','show','47809d8:2.snakemake_pipeline/preprocess/filter.py'],text=True)
cur=(ROOT/'2.snakemake_pipeline/preprocess/filter.py').read_text();start='# Create new Metadata_node_type annotations'
report['role_block_unchanged_since_47809d8']=old[old.index(start):old.index('dframe.write_parquet')].strip()==cur[cur.index(start):cur.index('dframe.write_parquet')].strip()
report['metadata_columns_tracked_clean']=subprocess.check_output(['git','diff','HEAD','--','2.snakemake_pipeline/metadata_columns.py'])==b''
(out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['role_block_unchanged_since_47809d8']
assert sum(x['rule']=='reference_marked_allele' for x in report['validation']['findings'])==10
assert all(x['identity_mismatch_count']==0 and x['unmapped_count']==0 for x in report['profiles'])
assert all(x['role_difference_count']==0 for x in report['profiles'] if x['stage'].endswith('_filtcells'))
print('PASS: all profile identities match current metadata; final filtered roles match configured policy; early-stage roles remain inconsistent.')
