"""Snapshot the eight-batch release audit, live CPG deltas and available HF labels.
B18/19 are deferred.

Read-only against metadata, shared datasets and S3. Creates a new evidence directory.
HF labels corroborate well labels, NOT the ancillary amino-acid/clone annotations.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import polars as pl

from audit_metadata import cell_changes, save_json, snapshot, tsv
from validate_metadata import ROOT, PM, BATCHES, validate, sha


def inspect(out, hf):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = validate()
    save_json(out / "semantic_validation.json", result)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": result["status"],
                "git_baseline": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "retrospective": True, "published": False, "files": [], "remote_objects": [], "hf": []}
    snapshot(out, "git_status.txt", subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    snapshot(out, "metadata.patch", subprocess.check_output(["git", "diff", "--", str(PM),
             "0.allele_data_qc", "2.snakemake_pipeline/inputs/configs", "2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv"], cwd=ROOT))
    paths = {ROOT / item["path"] for item in result["files"]}
    paths.update(p for p in Path(__file__).parent.glob("*") if p.is_file())
    paths.add(ROOT / "2.snakemake_pipeline/metadata_columns.py")
    for path in sorted(paths):
        manifest["files"].append(snapshot(out, Path("current") / path.relative_to(ROOT), path.read_bytes()))
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, connect_timeout=15,
                                        read_timeout=30, retries={"max_attempts": 2}))
    for item in result["files"]:
        local = Path(item["path"])
        if not local.is_relative_to(PM):
            continue
        rel = local.relative_to(PM)
        key = "cpg0020-varchamp/broad/workspace/metadata/platemaps/" + rel.as_posix()
        entry = {"relative_path": str(rel), "s3_uri": "s3://cellpainting-gallery/" + key,
                 "local_sha256": item["sha256"]}
        try:
            obj = s3.get_object(Bucket="cellpainting-gallery", Key=key)
            remote = obj["Body"].read()
            entry.update(remote_before=snapshot(out, Path("remote_before") / rel, remote),
                         version_id=obj.get("VersionId"), etag=obj["ETag"], last_modified=obj["LastModified"].isoformat())
            data = (ROOT / local).read_bytes()
            delimiter = "," if rel.suffix == ".csv" else "\t"
            changes = cell_changes(tsv(remote, delimiter), tsv(data, delimiter),
                                   ["Assay_Plate_Barcode"] if rel.suffix == ".csv" else ["well_position"])
            save_json(out / "remote_changes" / rel.with_suffix(".json"), changes)
            entry.update(bytes_equal=data == remote, cell_changes=len(changes))
        except Exception as error:
            entry["unverified_error"] = str(error)
            manifest["status"] = "blocked"
        manifest["remote_objects"].append(entry)
    manifest["hf_commit"] = subprocess.check_output(["git", "-C", str(hf), "rev-parse", "HEAD"], text=True).strip()
    manifest["hf_git_status"] = subprocess.check_output(["git", "-C", str(hf), "status", "--short"], text=True)
    for batch in result["batches"]:
        name = batch["batch"]
        number = name.rsplit("_", 1)[1]
        path = hf / "manifest" / f"manifest_Batch_{number}.parquet"
        if not path.exists():
            manifest["hf"].append({"batch": name, "status": "no_manifest_available"})
            continue
        cols = ["Metadata_Plate", "Metadata_Well", "Metadata_symbol", "Metadata_gene_allele", "Metadata_node_type"]
        projection = pl.scan_parquet(path).select(cols).unique().collect().sort(cols)
        record = {"batch": name, "path": str(path), "sha256": sha(path.read_bytes()),
                  "projection": snapshot(out, Path("hf") / f"{name}.csv", projection.write_csv().encode())}
        directory = ROOT / PM / name
        link = {r["Assay_Plate_Barcode"]: r["Plate_Map_Name"] for r in tsv((directory / "barcode_platemap.csv").read_bytes(), ",")}
        rows = {(p.stem, r["well_position"]): r for p in sorted((directory / "platemap").glob("*.txt")) for r in tsv(p.read_bytes())}
        mismatches, node_differences, unmatched, matched = [], [], [], set()
        for row in projection.to_dicts():
            key = (link.get(row["Metadata_Plate"]), row["Metadata_Well"])
            local = rows.get(key)
            if local is None:
                unmatched.append(row)
                continue
            matched.add(key)
            if any((local[c] or None) != row["Metadata_" + c] for c in ["symbol", "gene_allele"]):
                mismatches.append({"local": local, "hf": row})
            if (local["node_type"] or None) != row["Metadata_node_type"]:
                node_differences.append({"platemap": key[0], "well": key[1], "local": local["node_type"], "hf": row})
        record.update(matched_platemap_wells=len(matched), total_platemap_wells=len(rows),
                      label_mismatches=mismatches, node_differences=node_differences, unmatched=unmatched)
        manifest["hf"].append(record)
    source = ROOT / "0.allele_data_qc/inputs/allele_seq_confirm/VarChAMP_Allele_Collection_1Perc_ClinVar_dbNSFP_pLDDT_RSA_G2P_OMIM_MOI.parquet"
    cols = ["symbol", "gene_variant", "aa_change", "nt_change", "orf_id", "ccsb_mutation_id", "mislocalization_seq_final"]
    projection = pl.scan_parquet(source).select(cols).collect()
    manifest["allele_collection"] = {"path": str(source.relative_to(ROOT)), "sha256": sha(source.read_bytes()),
        "projection": snapshot(out, "allele_collection.csv", projection.write_csv().encode())}
    # Verify no metadata changed while the source comparison was running.
    if validate() != result:
        raise RuntimeError("Metadata changed during audit; discard this incomplete evidence and rerun")
    assert len(manifest["hf"]) == len(BATCHES), "Source coverage must include all in-scope batches"
    assert len(manifest["remote_objects"]) == len({x["s3_uri"] for x in manifest["remote_objects"]}) == 24, "Expected 16 platemaps and 8 barcode maps"
    manifest["evidence_hashes"] = [{"path": str(p.relative_to(out)), "sha256": sha(p.read_bytes())}
                                   for p in sorted(out.rglob("*")) if p.is_file()]
    save_json(out / "manifest.json", manifest)
    digest = sha((out / "manifest.json").read_bytes())
    (out / "manifest.sha256").write_text(digest + "  manifest.json\n")
    print(json.dumps({"evidence": str(out), "status": manifest["status"], "manifest_sha256": digest,
                      "remote_objects": manifest["remote_objects"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hf", type=Path, default=Path("/work/oppy/datasets/mislocus_shared_rs/MisLocus"))
    args = parser.parse_args()
    inspect(args.output, args.hf)
