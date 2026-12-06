"""Read-only name/replicate/feature coverage audit; run from the imaging repository.
Writes only new coverage.json and coverage.sha256 next to this script.
No model runs, phenotype-call recomputation, metadata edits or uploads.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import polars as pl

ROOT = Path.cwd().resolve()
OTHER = ROOT.parent / "varchamp_onepercent"
OUT = Path(__file__).resolve().parent
BATCHES = [7, 8, 11, 12, 13, 14, 15, 16]
FEATURES = ["GFP", "DNA", "Mito", "AGP", "Morph", "GFP_ADJ"]
inputs = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = path.read_bytes()
    inputs[str(path)] = digest(data)
    return data


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))


def pair(batch):
    return [int(b) for b in batch.rsplit("_", 1)[1].split("-")]


def present(value):
    return value is not None and math.isfinite(value)


unified_path = OTHER / "data/processed/2.06-mt-int-unified-table/unified_slim.parquet"
unified_bytes = read(unified_path)
summary = json.loads(read(unified_path.parent / "summary.json"))
record = next(x for x in summary["outputs"] if x["path"] == str(unified_path.relative_to(OTHER)))
assert digest(unified_bytes) == record["sha256"]
unified = pl.read_parquet(unified_bytes)
imaging = unified.filter(pl.col("img_pheno_score").is_not_null())
assert imaging["gene_variant"].n_unique() == imaging.height == 756
source_path = OTHER / "data/external/imaging_phenotype_summary.tsv"
source_bytes = read(source_path)
onepercent_summary = json.loads(read(OTHER / "data/processed/2.05-mt-int-onepercent-variants/summary.json"))
source_record = next(x for x in onepercent_summary["inputs"] if x["path"] == str(source_path.relative_to(OTHER)))
assert digest(source_bytes) == source_record["sha256"]
columns = ["gene_variant", "Metadata_Bio_Batch", "img_pheno_hit", "img_misloc_hit", "img_misloc_score"]
columns += [f"AUROC_BioRep{i}_{feature}" for i in [1, 2] for feature in FEATURES]
source = pl.read_csv(source_bytes, separator="\t", columns=columns, infer_schema_length=10000)
assert source["gene_variant"].n_unique() == source.height == 794
source_rows = {r["gene_variant"]: r for r in source.to_dicts()}
imaging_names = set(imaging["gene_variant"])
assert imaging_names <= source_rows.keys()

metadata, filtered, observed = {}, {}, set()
profile_projections, old_names = [], {}
for batch in BATCHES:
    config_path = next((ROOT / "2.snakemake_pipeline/inputs/configs").glob(f"*_Batch_{batch}.json"))
    config = json.loads(read(config_path))
    name = config["Metadata_Batch"]
    metadata[batch], old_names[batch] = set(), set()
    for path in sorted((ROOT / "2.snakemake_pipeline/inputs/metadata/platemaps" / name).glob("platemap/*.txt")):
        current = rows(read(path))
        metadata[batch].update(r["gene_allele"] for r in current if r["gene_allele"] and r["symbol"])
        before = subprocess.check_output(["git", "show", "47809d8:" + str(path.relative_to(ROOT))], cwd=ROOT)
        old_names[batch].update(r["gene_allele"] for r in rows(before) if r["gene_allele"] and r["symbol"])
    profile = ROOT / "2.snakemake_pipeline/outputs/batch_profiles" / name / (config["pipeline"] + ".parquet")
    projection = pl.scan_parquet(profile).select("Metadata_gene_allele", "Metadata_symbol").unique().collect().sort("Metadata_gene_allele", "Metadata_symbol")
    filtered[batch] = set(projection["Metadata_gene_allele"].drop_nulls())
    profile_projections.append({"path": str(profile.relative_to(ROOT)), "projection_sha256": digest(projection.write_csv().encode()),
                                "projection_columns": projection.columns, "full_profile_hashed": False})
    for stage, filename in [("standard", "metrics.csv"), ("gfp", "metrics_gfp_adj.csv")]:
        path = ROOT / "2.snakemake_pipeline/outputs/classification_analyses" / name / config["pipeline"] / filename
        metrics = pl.read_csv(read(path), columns=["allele_0", "allele_1", "Metadata_Feature_Type", "AUROC"])
        for r in metrics.iter_rows(named=True):
            if not present(r["AUROC"]):
                continue
            a0, a1 = r["allele_0"], r["allele_1"]
            variant = a0 if a0 and "_" in a0 and a1 == a0.split("_", 1)[0] else (
                a1 if a1 and "_" in a1 and a0 == a1.split("_", 1)[0] else None)
            if variant:
                observed.add((variant, batch, "GFP_ADJ" if stage == "gfp" else r["Metadata_Feature_Type"]))

old_observations, source_universe, per_variant = set(), set(), []
for name, row in source_rows.items():
    batches = pair(row["Metadata_Bio_Batch"])
    for i, batch in enumerate(batches, 1):
        for feature in FEATURES:
            key = (name, batch, feature)
            source_universe.add(key)
            if present(row[f"AUROC_BioRep{i}_{feature}"]):
                old_observations.add(key)
    per_variant.append({"gene_variant": name, "in_unified_imaging": name in imaging_names,
        "source_bio_batch": row["Metadata_Bio_Batch"], "source_pheno_hit": row["img_pheno_hit"],
        "source_misloc_hit": row["img_misloc_hit"],
        "metadata_batches": [b for b in batches if name in metadata[b]],
        "filtered_profile_batches": [b for b in batches if name in filtered[b]],
        "standard_classification_batches": [b for b in batches if any((name, b, f) in observed for f in FEATURES[:-1])],
        "gfp_adjusted_batches": [b for b in batches if (name, b, "GFP_ADJ") in observed]})
missing_observations = sorted(old_observations - observed)
assert not missing_observations
assert all(len(r["metadata_batches"]) == 2 and r["filtered_profile_batches"] and r["standard_classification_batches"] for r in per_variant)

archive = ROOT / "0.allele_data_qc/outputs/metadata_provenance/drop_deprecated_20261205T212618Z"
receipt_bytes = read(archive / "receipt.json")
assert digest(receipt_bytes) == (archive / "receipt.sha256").read_text().split()[0]
receipt = json.loads(receipt_bytes)
for item in receipt["files"]:
    before, after = read(archive / item["before"]["path"]), read(ROOT / item["path"])
    assert digest(before) == item["before"]["sha256"] and digest(after) == item["after"]["sha256"]
    dropped = set(item["removed_columns"])
    assert [{k: v for k, v in r.items() if k not in dropped} for r in rows(before)] == rows(after)

groups = []
for group in sorted(imaging["img_Metadata_Bio_Batch"].unique()):
    subset = imaging.filter(pl.col("img_Metadata_Bio_Batch") == group)
    names = set(subset["gene_variant"])
    batches = pair(group)
    assert names <= metadata[batches[0]] & metadata[batches[1]]
    groups.append({"bio_batch": group, "imaging_variants": len(names), "reported_hits": subset["img_pheno_hit"].sum(),
                   "missing_from_corrected_metadata": [], "missing_from_all_source_replicate_results": [],
                   "pre_round_metadata_names_removed_or_renamed": sorted((old_names[batches[0]] | old_names[batches[1]]) - (metadata[batches[0]] | metadata[batches[1]]))})
result = {"status": "no_reported_1pct_imaging_alleles_or_recorded_measurement_coverage_lost",
    "pipeline_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "unified_checkout_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OTHER, text=True).strip(),
    "unified_producing_commit": summary["code"]["commit"], "scope_batches": BATCHES, "deferred_batches": [18, 19],
    "unified_imaging_variants": imaging.height, "unified_phenotype_hit_variants": imaging["img_pheno_hit"].sum(),
    "unified_mislocalization_measured": imaging["img_misloc_score"].is_not_null().sum(),
    "unified_mislocalization_hit_variants": imaging["img_misloc_hit"].sum(),
    "upstream_imaging_variants": source.height, "old_allele_replicate_feature_observations": len(old_observations),
    "missing_old_observations": missing_observations,
    "new_observations_in_same_source_pairs": sorted((observed & source_universe) - old_observations),
    "groups": groups, "per_variant": sorted(per_variant, key=lambda r: r["gene_variant"]),
    "specific_alleles": unified.filter(pl.col("gene_variant").is_in(["MVK_Ile268Thr", "TPM1_Ala277Val", "TPM1_Asp175Asn"])).select(
        "gene_variant", "img_pheno_score", "img_pheno_hit", "sources").to_dicts(),
    "limitations": ["Exact gene_variant/gene_allele name matching, with no fuzzy aliases or stale construct-ID joins; not a new SPDI/clone validation.",
        "A current observation requires finite AUROC from a genuine same-gene WT-versus-variant comparison in the original biological replicate and feature type; identical-allele controls do not count.",
        "No requirement that previously unmeasured replicates/features acquire results. No assertion that numeric scores or recomputed hit calls are identical.",
        "External Lacoste-only calls are separate sources and are not expected in this 1% pipeline.",
        "Downstream notebooks and the unified table were not regenerated. Future integration must retain curated identity mappings; do not reconstruct them from deprecated platemap fields."],
    "profile_metadata_projections": profile_projections, "inputs_sha256": inputs,
    "audit_script_sha256": digest(Path(__file__).read_bytes()), "metadata_or_s3_modified": False}
for path, expected in inputs.items():
    assert digest(Path(path).read_bytes()) == expected, f"Input changed during audit: {path}"
with (OUT / "coverage.json").open("x") as handle:
    handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
with (OUT / "coverage.sha256").open("x") as handle:
    handle.write(digest((OUT / "coverage.json").read_bytes()) + "  coverage.json\n")
print(json.dumps({k: result[k] for k in ["status", "unified_imaging_variants", "unified_phenotype_hit_variants", "unified_mislocalization_measured", "unified_mislocalization_hit_variants", "upstream_imaging_variants", "old_allele_replicate_feature_observations", "missing_old_observations"]}, indent=2))
print("New observations within the same source replicate pairs:", len(result["new_observations_in_same_source_pairs"]))
