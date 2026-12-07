"""Read-only supplementary checks; run from repository root. Creates a NEW JSON result."""
import ast, csv, hashlib, json, re, subprocess, tempfile
from pathlib import Path
from collections import Counter
import pandas as pd
import polars as pl
ROOT=Path.cwd(); OUT=Path(__file__).resolve().parent; sibling=ROOT.parent/'varchamp_imaging'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report={'source_inventory':[], 'source_matches':[], 'metrics':[], 'caches':[], 'migration_checks':{}}
pattern=re.compile(r'wt_role_corrections|reference_marked_allele|Metadata_orf_id_wt|SHOC2|LMNA|RAF1|WTPMP22|KLH3|KHL3|MVK_.*IIe|cNC|node_type.*replace|node_type.*when')
for repository in [ROOT,sibling]:
 files=subprocess.check_output(['git','-C',str(repository),'ls-files'],text=True).splitlines()
 for name in files:
  path=repository/name
  if '/outputs/' in name or name.startswith(('data/','scratch/')) or path.suffix not in {'.py','.ipynb','.smk','.sh','.json','.yaml','.yml'} or not path.is_file():continue
  report['source_inventory'].append({'repository':repository.name,'path':name,'sha256':sha(path)})
  if path.suffix=='.ipynb':
   parts=[(f'cell {i}', ''.join(c['source'])) for i,c in enumerate(json.loads(path.read_text())['cells']) if c['cell_type']=='code']
  else:parts=[('file',path.read_text())]
  for part,text in parts:
   for line,content in enumerate(text.splitlines(),1):
    if pattern.search(content):report['source_matches'].append({'repository':repository.name,'path':name,'part':part,'line':line,'text':content})
for batch in sorted((ROOT/'2.snakemake_pipeline/outputs/classification_analyses').iterdir()):
 files=list(batch.glob('*/metrics.csv'))
 if not files:continue
 p=files[0];df=pl.read_csv(p).filter(pl.col('Metadata_Control')==False)
 bad=df.filter(pl.col('allele_1').str.contains('_') & (pl.col('allele_0')!=pl.col('allele_1')))
 item={'path':str(p.relative_to(ROOT)),'sha256':sha(p),'experimental_rows':len(df),'mutant_as_reference_rows':len(bad),'focus_genes':[]}
 if batch.name.endswith(('Batch_13','Batch_14')):
  for gene in ['SHOC2','LMNA','RAF1']:
   selected=df.filter(pl.col('allele_1')==gene)
   item['focus_genes'].append({'gene':gene,'classifier_rows':len(selected),'variants':selected['allele_0'].n_unique(),'wt_wells':selected['well_1'].unique().sort().to_list()})
 report['metrics'].append(item)
for rel in ['2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv','3.downstream_analyses/inputs/1.plate_well_qc_metrics/allele_meta_df.parquet','3.downstream_analyses/outputs/0.img_metadata_qc/img_well_qc_sum_df.parquet']:
 p=ROOT/rel;df=pl.read_csv(p,separator='\t') if p.suffix=='.tsv' else pl.read_parquet(p)
 bad=df.filter(pl.col('symbol').is_not_null() & (pl.col('symbol')==pl.col('gene_allele')) & (pl.col('node_type')=='allele'))
 report['caches'].append({'path':rel,'sha256':sha(p),'rows':len(df),'bare_wt_marked_allele':len(bad)})
p=sibling/'data/processed/1.02-rs-img-joint-profiles/wells.csv';w=pl.read_csv(p,infer_schema_length=10000)
report['downstream_wells']={'path':str(p),'sha256':sha(p),'focus_roles':w.filter(pl.col('gene').is_in(['SHOC2','LMNA','RAF1']) & (pl.col('gene')==pl.col('allele'))).group_by('gene','role','original_role','role_corrected').len().sort('gene','role').to_dicts()}
# Execute the existing tiny correction function alone, without notebook execution/import side effects.
p=sibling/'src/varchamp_imaging/onepercent.py';tree=ast.parse(p.read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_apply_wt_role_corrections')
namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),str(p),'exec'),namespace)
spec={'batch/plate/B23':{'gene':'SHOC2','original_role':'allele','corrected_role':'disease_wt'}}
frame=pd.DataFrame([{'key':'batch/plate/B23','gene':'SHOC2','allele':'SHOC2','role':'disease_wt'}])
try:namespace['_apply_wt_role_corrections'](frame,spec)
except ValueError as exc:report['migration_checks']['already_corrected_input_rejected_by_old_override']=str(exc)
else:raise AssertionError('Expected old correction to reject a corrected WT role')
required=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='META' for t in n.targets))
meta=ast.literal_eval(required);assert 'Metadata_orf_id_wt' in meta
with tempfile.TemporaryDirectory() as tmp:
 fixture=Path(tmp)/'cleaned_profile.parquet'
 pd.DataFrame({k:['fixture'] for k in meta if k not in {'Metadata_Site','Metadata_orf_id_wt'}}).to_parquet(fixture)
 try:pd.read_parquet(fixture,columns=[k for k in meta if k!='Metadata_Site'])
 except Exception as exc:
  assert 'Metadata_orf_id_wt' in str(exc)
  report['migration_checks']['cleaned_profile_rejected_by_current_reader']=str(exc)
 else:raise AssertionError('Expected missing deprecated ORF column to be rejected')
assert all(x['mutant_as_reference_rows']==0 for x in report['metrics'])
assert [x['bare_wt_marked_allele'] for x in report['caches']]==[10,10,200]
report['scope_counts']=dict(Counter(x['repository'] for x in report['source_inventory']))
with (OUT/'consumer_checks.json').open('x') as handle:json.dump(report,handle,indent=2);handle.write('\n')
print(json.dumps({'scope_counts':report['scope_counts'],'metrics_files':len(report['metrics']),'cache_bad_role_rows':[x['bare_wt_marked_allele'] for x in report['caches']],'migration_checks':report['migration_checks']},indent=2))
