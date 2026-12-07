"""Apply only the reviewed ten roles; preserve before/after bytes and assert other values unchanged."""
from pathlib import Path
import json,sys,shutil,io,csv,subprocess,base64
from datetime import datetime,timezone
import polars as pl
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'0.allele_data_qc/scripts'))
from audit_metadata import sha,snapshot,save_json,replay_notebook,tsv,cell_changes,PM,QC
from validate_metadata import validate
OUT=ROOT/QC/'outputs/metadata_provenance/wt_roles_refresh_20261206'
OUT.mkdir(exist_ok=False)
head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
# Reuse the sealed, unchanged sequencing inputs; verify each against its current source.
prior=ROOT/QC/'outputs/metadata_provenance/administrator_release_20261206'
for p in (prior/'current'/QC/'inputs').rglob('*'):
 if p.is_file():
  rel=p.relative_to(prior/'current');assert p.read_bytes()==(ROOT/rel).read_bytes(),rel
  snapshot(OUT,Path('current')/rel,p.read_bytes())
notebook=QC/'scripts/1_allele_seq_confirmation.ipynb'
snapshot(OUT,Path('current')/notebook,(ROOT/notebook).read_bytes())
replay_notebook(OUT)
changes=[];targets={};plans=[]
for p in sorted((OUT/'replayed_platemaps').glob('*/platemap/*.txt')):
 rel=p.relative_to(OUT/'replayed_platemaps');before=(ROOT/PM/rel).read_bytes();after=p.read_bytes()
 diffs=cell_changes(tsv(before),tsv(after),['well_position'])
 assert all(x['column']=='node_type' and x['before']=='allele' and x['after']=='disease_wt' for x in diffs),rel
 rows={r['well_position']:r for r in tsv(before)}
 for x in diffs:
  r=rows[x['key']['well_position']];assert r['symbol']==r['gene_allele'] and r['symbol'] in {'RAF1','SHOC2','LMNA'}
  targets[(rel.parts[0],p.stem,r['well_position'])]=r
 changes.extend(dict(x,file=str(rel)) for x in diffs)
 for root in [PM,QC/'outputs/corrected_platemaps']:
  path=root/rel;assert (ROOT/path).read_bytes()==before
  if before!=after:plans.append((path,before,after,len(diffs)))
assert len(changes)==len(targets)==10
# Update the duplicate-preserving combined view, never deduplicate it.
rel=Path('2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv');before=(ROOT/rel).read_bytes();rows=tsv(before);n=0
for r in rows:
 matches=[old for old in targets.values() if all(r[c]==old[c] for c in ['imaging_well','imaging_plate_R1','imaging_plate_R2'])]
 if matches:
  assert r['symbol']==r['gene_allele']==matches[0]['symbol'] and r['node_type']=='allele'
  r['node_type']='disease_wt';n+=1
assert n==10
buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
after=buf.getvalue().encode();oldrows=tsv(before)
assert all({k:v for k,v in a.items() if k!='node_type'}=={k:v for k,v in b.items() if k!='node_type'} for a,b in zip(oldrows,rows))
plans.append((rel,before,after,n))
for rel,count in [(Path('3.downstream_analyses/inputs/1.plate_well_qc_metrics/allele_meta_df.parquet'),10),(Path('3.downstream_analyses/outputs/0.img_metadata_qc/img_well_qc_sum_df.parquet'),200)]:
 before=(ROOT/rel).read_bytes();old=pl.read_parquet(io.BytesIO(before));mask=pl.lit(False)
 for (batch,plate,well),r in targets.items():
  mask=mask|((pl.col('Metadata_Batch')==batch)&(pl.col('plate_map_name')==plate)&(pl.col('well_position')==well)&(pl.col('symbol')==r['symbol'])&(pl.col('gene_allele')==r['gene_allele']))
 selected=old.filter(mask);assert selected.height==count and selected['node_type'].unique().to_list()==['allele']
 new=old.with_columns(pl.when(mask).then(pl.lit('disease_wt')).otherwise(pl.col('node_type')).alias('node_type'))
 assert new.drop('node_type').equals(old.drop('node_type')) and new.schema==old.schema
 buf=io.BytesIO();new.write_parquet(buf);plans.append((rel,before,buf.getvalue(),count))
# Record current uncommitted runtime files separately from the metadata edits.
runtime=[]
for rel in subprocess.check_output(['git','diff','--name-only'],text=True).splitlines():
 if not rel.startswith(('1.image_preprocess_qc/inputs/','2.snakemake_pipeline/')):continue
 p=ROOT/rel
 if p.is_symlink():runtime.append({'path':rel,'working_symlink':str(p.readlink()),'git_before':subprocess.check_output(['git','show',f'{head}:{rel}']).decode()});continue
 data=p.read_bytes();old=subprocess.check_output(['git','show',f'{head}:{rel}'])
 runtime.append({'path':rel,'working_sha256':sha(data),'committed_sha256':sha(old),'working_snapshot':snapshot(OUT,Path('runtime_current')/rel,data),'committed_snapshot':snapshot(OUT,Path('runtime_committed')/rel,old)})
assert len(runtime)==17
# Preserve rule-level execution records BEFORE a new run can supersede them.
records=[]
for p in (ROOT/'2.snakemake_pipeline/.snakemake/metadata').iterdir():
 try:name=base64.urlsafe_b64decode(p.name).decode()
 except Exception:continue
 if any(f'Batch_{b}/' in name for b in [7,8,11,12,13,14,15,16,18,19]):
  records.append({'output':name,'record':snapshot(OUT,Path('historical_snakemake_records')/p.name,p.read_bytes())})
receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'git_before':head,'scope':'Only ten B13/14 WT role corrections; no gene/allele identity or control-policy changes. Metadata-cache annotations only; no image measurements recomputed.','platemap_changes':changes,'files':[],'uncommitted_runtime':runtime,'historical_snakemake_records':records,'original_launch_time_file_hashes_available':False}
for rel,before,after,count in plans:
 receipt['files'].append({'path':str(rel),'changed_role_cells':count,'before':snapshot(OUT,Path('before')/rel,before),'after':snapshot(OUT,Path('after')/rel,after)})
save_json(OUT/'plan.json',receipt)
# All validation and recovery snapshots precede the first installation.
for rel,before,after,count in plans:
 target=ROOT/rel;assert target.read_bytes()==before
 temporary=target.with_name(target.name+'.wt-role-new');assert not temporary.exists()
 temporary.write_bytes(after);temporary.replace(target)
after_validation=validate(ROOT);assert after_validation['status']=='no_blockers_in_checked_rules'
assert not any(x['rule']=='reference_marked_allele' for x in after_validation['findings'])
old_audit=json.loads((ROOT/QC/'outputs/metadata_provenance/upstream_roles_audit_20261206/audit.json').read_text())['validation']
remaining=lambda r:sorted((x['batch'],x['file'],x['well'],x['detail']) for x in r['findings'] if x['rule']=='pipeline_reassigns_node_type' and x['detail']!='allele -> disease_wt')
assert remaining(after_validation)==remaining(old_audit) and len(remaining(after_validation))==68
save_json(OUT/'semantic_validation.json',after_validation)
receipt['status']='local_metadata_refreshed_profiles_not_recomputed';receipt['other_68_role_differences_unchanged']=True
save_json(OUT/'receipt.json',receipt);(OUT/'receipt.sha256').write_text(sha((OUT/'receipt.json').read_bytes())+'  receipt.json\n')
print(json.dumps({'evidence':str(OUT),'files_changed':len(plans),'platemap_role_changes':len(changes),'other_role_differences_unchanged':68,'semantic_status':after_validation['status']},indent=2))
