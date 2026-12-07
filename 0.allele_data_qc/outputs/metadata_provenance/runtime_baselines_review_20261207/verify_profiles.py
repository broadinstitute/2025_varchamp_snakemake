import sys,json,hashlib,subprocess
from pathlib import Path
import polars as pl
import pyarrow.parquet as pq
sys.path.insert(0,'2.snakemake_pipeline')
from launch_provenance import digest_file, verify
root=Path.cwd().resolve();pipe=root/'2.snakemake_pipeline'
frozen=pipe/'outputs/wt_role_refresh_20261206/workspace/2.snakemake_pipeline'
key=['Metadata_Plate','Metadata_well_position','Metadata_ImageNumber','Metadata_ObjectNumber']
identity=['Metadata_symbol','Metadata_gene_allele'];role='Metadata_node_type'
commit=subprocess.check_output(['git','rev-parse','393be15'],text=True).strip()
report={'canonical_runtime_commit':commit,'scope':'Validate completed profile artifacts while original full workflow may still be classifying; not a full-workflow completion receipt.','batches':[]}
for batch in ['2025_01_27_Batch_13','2025_01_28_Batch_14']:
 launch_path=next((frozen/'outputs/launch_provenance'/batch).glob('*/launch.json'))
 launch=json.loads(launch_path.read_text())
 assert not verify(launch['files'],fail=False)
 for r in launch['files']:
  if r['kind']=='data':continue
  relative=str(Path(r['path']).relative_to(frozen.parent))
  assert hashlib.sha256(subprocess.check_output(['git','show',f'{commit}:{relative}'])).hexdigest()==r['sha256'],relative
 b={'batch':batch,'actual_launch_head':launch['git_commit'],'launch_sha256':digest_file(launch_path)['sha256'],'launch_inputs_unchanged':True,'canonical_runtime_bytes_match_all_launch_source_snapshots':True,'profiles':[]}
 for stage in ['profiles_tcdropped_filtered_var_mad_outlier','profiles_tcdropped_filtered_var_mad_outlier_featselect_filtcells']:
  old=pipe/'outputs/batch_profiles'/batch/(stage+'.parquet');new=frozen/'outputs/batch_profiles'/batch/(stage+'.parquet')
  old_features=sorted(c for c in pq.read_schema(old).names if not c.startswith('Metadata_'));new_features=sorted(c for c in pq.read_schema(new).names if not c.startswith('Metadata_'))
  feature_set_equal = old_features==new_features
  if not stage.endswith('filtcells'):
   assert feature_set_equal,(batch,stage,'unpruned feature columns differ')
  comparison_features=sorted(set(old_features)&set(new_features))
  projections=[]
  for p in [old,new]:
   f=pl.scan_parquet(p).select(key+identity+[role]+[pl.struct(comparison_features).hash(seed=0).alias('measurement_hash')]).collect()
   assert not f.select(key).is_duplicated().any()
   projections.append(f)
  before,after=projections
  joined=before.join(after,on=key,how='inner',suffix='_after',validate='1:1')
  assert joined.height==before.height==after.height
  assert joined.filter(pl.any_horizontal([pl.col(c)!=pl.col(c+'_after') for c in identity])).height==0
  diffs=joined.filter(pl.col(role)!=pl.col(role+'_after'))
  measurements=joined.filter(pl.col('measurement_hash')!=pl.col('measurement_hash_after')).height
  assert measurements==0,(batch,stage,measurements)
  # Five corrected wells x four timepoints per batch.
  expected=20 if stage.endswith('outlier') else 0
  changed_wells=diffs.select(['Metadata_Plate','Metadata_well_position',role,role+'_after']).unique()
  assert changed_wells.height==expected,(batch,stage,changed_wells.height)
  if expected:
   assert diffs.filter((pl.col(role)!='allele')|(pl.col(role+'_after')!='disease_wt')).height==0
  b['profiles'].append({'stage':stage,'path':str(new),'sha256':digest_file(new)['sha256'],'bytes':new.stat().st_size,'rows':after.height,'measurement_columns':len(new_features),'feature_set_equal':feature_set_equal,'old_only_features':sorted(set(old_features)-set(new_features)),'new_only_features':sorted(set(new_features)-set(old_features)),'measurement_hash_mismatch_rows':measurements,'identity_changes':0,'changed_plate_wells':changed_wells.to_dicts()})
  print(batch,stage,'verified',after.height,'rows',flush=True)
 report['batches'].append(b)
Path('/tmp/refreshed_profiles_verified.json').write_text(json.dumps(report,indent=2)+'\n')
