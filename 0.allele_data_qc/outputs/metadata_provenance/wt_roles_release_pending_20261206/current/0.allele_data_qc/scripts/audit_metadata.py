"""Read-only metadata release audit. Writes only a NEW evidence directory; never publishes.

Run from the repository root: python 0.allele_data_qc/scripts/audit_metadata.py
The companion Jupyter notebook calls the same entry point. Git HEAD is a recorded
comparison baseline, NOT a claim about which bytes existed at pipeline launch.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import polars as pl
from validate_metadata import validate
from metadata_columns import deprecated_columns

ROOT = Path(__file__).resolve().parents[2]
QC = Path("0.allele_data_qc")
PM = Path("2.snakemake_pipeline/inputs/metadata/platemaps")
MIRROR = Path("/work/oppy/datasets/cpg0020-varchamp/broad/workspace/metadata/platemaps")
BUCKET = "cellpainting-gallery"
PREFIX = "cpg0020-varchamp/broad/workspace/metadata/platemaps/"
FIELDS = ["symbol", "gene_allele", "node_type"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    def finite(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return {"nonfinite_float": str(obj)}
        if isinstance(obj, dict):
            return {k: finite(v) for k, v in obj.items()}
        if isinstance(obj, (tuple, list)):
            return [finite(v) for v in obj]
        return obj
    path.write_text(json.dumps(finite(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot(out, name, data):
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path.relative_to(out)), "sha256": sha(data), "bytes": len(data)}


def equal(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def cell_changes(before, after, keys):
    """Keyed, order-independent audit; reject duplicate identities instead of hiding them."""
    def index(rows):
        result = {}
        for row in rows:
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"Duplicate audit key: {key}")
            result[key] = row
        return result
    old, new = index(before), index(after)
    changes = []
    for key in sorted(old.keys() | new.keys(), key=str):
        identity = dict(zip(keys, key))
        if key not in old or key not in new:
            changes.append({"key": identity, "operation": "add_row" if key in new else "remove_row",
                            "before": old.get(key), "after": new.get(key)})
            continue
        for col in sorted(old[key].keys() | new[key].keys()):
            a, b = old[key].get(col), new[key].get(col)
            if col not in old[key] or col not in new[key] or not equal(a, b):
                changes.append({"key": identity, "column": col, "before": a, "after": b,
                                "operation": "change_cell"})
    return changes


def tsv(data, delimiter="\t"):
    return list(csv.DictReader(io.StringIO(data.decode()), delimiter=delimiter))


def replay_notebook(out):
    """Execute every code cell against snapshotted inputs, never against live output paths."""
    source = out / "current" / QC / "scripts/1_allele_seq_confirmation.ipynb"
    notebook = json.loads(source.read_text())
    namespace = {"display": lambda *args: None}
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="varchamp-metadata-replay-") as tmp:
        tmp = Path(tmp)
        (tmp / "scripts").mkdir()
        (tmp / "inputs").symlink_to(out / "current" / QC / "inputs", target_is_directory=True)
        try:
            os.chdir(tmp / "scripts")
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), f"qc-notebook-cell-{i}", "exec"), namespace)
        finally:
            os.chdir(cwd)
        for p in sorted((tmp / "outputs/corrected_platemaps").glob("*/platemap/*.txt")):
            rel = p.relative_to(tmp / "outputs/corrected_platemaps")
            snapshot(out, Path("replayed_platemaps") / rel, p.read_bytes())
    return namespace["BATCHES"].split()


def audit(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "git_baseline": base,
                "retrospective": True, "launch_time_input_hashes_available": False,
                "software_versions": {"python": sys.version, "polars": pl.__version__, "boto3": boto3.__version__},
                "prior_local_repairs": [],
                "files": [], "platemaps": [], "run_checks": [], "blockers": [],
                "scope": "Eight public QC batches; B18/B19 deferred. Deprecated construct columns removed; final identities preserved. No image measurements recomputed."}
    save_json(out / "status.json", {"status": "in_progress"})
    semantic = validate(ROOT)
    save_json(out / "semantic_validation.json", semantic)
    manifest["semantic_validation_status"] = semantic["status"]
    if semantic["status"] != "no_blockers_in_checked_rules":
        manifest["blockers"].append("Eight-batch final-identity validation failed; see semantic_validation.json")
    # Preserve the entire relevant input set and each changed artifact before replay.
    changed = subprocess.check_output(["git", "diff", base, "--name-only"], cwd=ROOT, text=True).splitlines()
    selected = {p for p in changed if p.startswith((str(QC), str(PM),
                "2.snakemake_pipeline/inputs/configs/", "3.downstream_analyses/")) or p.endswith("oneperc_platemaps.tsv")}
    selected |= {str(p.relative_to(ROOT)) for directory in [QC / "inputs", PM, QC / "outputs/corrected_platemaps",
                 Path("2.snakemake_pipeline/inputs/configs"), Path("3.downstream_analyses/inputs/1.plate_well_qc_metrics")]
                 for p in (ROOT / directory).rglob("*") if p.is_file()}
    selected |= {str(p.relative_to(ROOT)) for p in (ROOT / QC / "scripts").glob("*") if p.is_file()}
    selected.update({"pyproject.toml", "pixi.lock",
                     "2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv",
                     "2.snakemake_pipeline/metadata_columns.py", "2.snakemake_pipeline/utils.py",
                     "2.snakemake_pipeline/preprocess/annotate.py",
                     "2.snakemake_pipeline/preprocess/filter.py", "2.snakemake_pipeline/rules/common.smk",
                     "2.snakemake_pipeline/launch_provenance.py",
                     "2.snakemake_pipeline/run_snakemake_pipeline.sh",
                     "2.snakemake_pipeline/classification/RUN_CONTROL_GFP_CLASSIFICATION.sh",
                     "2.snakemake_pipeline/tests/test_launch_provenance.py"})
    selected.add("3.downstream_analyses/outputs/0.img_metadata_qc/img_well_qc_sum_df.parquet")
    for rel in sorted(selected):
        path = ROOT / rel
        item = {"repository_path": rel, "current": snapshot(out, Path("current") / rel, path.read_bytes())}
        old = subprocess.run(["git", "show", f"{base}:{rel}"], cwd=ROOT, capture_output=True)
        if old.returncode == 0:
            item["git_before"] = snapshot(out, Path("git_before") / rel, old.stdout)
        manifest["files"].append(item)
    for receipt in sorted((ROOT / QC / "outputs/metadata_provenance").glob("*/*receipt.json")):
        manifest["prior_local_repairs"].append({"source": str(receipt.relative_to(ROOT)),
            "snapshot": snapshot(out, Path("prior_local_repairs") / receipt.parent.name / receipt.name, receipt.read_bytes())})
    batches = replay_notebook(out)
    ledger = {}
    for p in sorted((out / "replayed_platemaps").glob("*/platemap/*.txt")):
        rel = p.relative_to(out / "replayed_platemaps")
        expected = p.read_bytes()
        corrected = out / "current" / QC / "outputs/corrected_platemaps" / rel
        pipeline = out / "current" / PM / rel
        if corrected.read_bytes() != expected or pipeline.read_bytes() != expected:
            raise ValueError(f"Notebook replay does not match existing files: {rel}")
        before = (out / "git_before" / PM / rel).read_bytes()
        old_rows = {r["well_position"]: r for r in tsv(before)}
        new_rows = {r["well_position"]: r for r in tsv(expected)}
        for well, row in new_rows.items():
            edits = {c: (old_rows[well].get(c), row.get(c)) for c in row
                     if old_rows[well].get(c) != row.get(c)}
            if edits:
                ledger[(rel.parts[0], p.stem, well)] = {"edits": edits, "before": old_rows[well], "after": row}
        save_json(out / "changes/git_to_corrected" / rel.with_suffix(".json"),
                  cell_changes(tsv(before), tsv(expected), ["well_position"]))
        raw = (out / "current" / QC / "inputs/platemaps" / rel).read_bytes()
        save_json(out / "changes/raw_to_corrected" / rel.with_suffix(".json"),
                  cell_changes(tsv(raw), tsv(expected), ["well_position"]))
    # Reproduce metadata-only edits to existing measurement caches from the platemap ledger.
    # These are derived local files, not objects to publish to CPG's platemap prefix.
    for item in manifest["files"]:
        rel = item["repository_path"]
        if "git_before" not in item or item["current"]["sha256"] == item["git_before"]["sha256"]:
            continue
        before = (out / item["git_before"]["path"]).read_bytes()
        after = (out / item["current"]["path"]).read_bytes()
        if rel.endswith(".parquet"):
            old, new = pl.read_parquet(io.BytesIO(before)), pl.read_parquet(io.BytesIO(after))
            # Historical caches are unchanged; replay only fields still in the active schema.
            legacy = deprecated_columns(new.columns)
            item["legacy_columns_retained_in_cache"] = legacy
            item["replay_scope"] = "Retained schema only; deprecated cache annotations are not authoritative"
            old_active = old.drop(deprecated_columns(old.columns))
            new_active = new.drop(legacy)
            rows = []
            for row in old_active.to_dicts():
                change = ledger.get((row["Metadata_Batch"], row["plate_map_name"], row["well_position"]))
                if change:
                    if not change["after"].get("gene_allele"):
                        continue
                    for col, (_, value) in change["edits"].items():
                        if col in row:
                            row[col] = value or None
                rows.append(row)
            replay = pl.DataFrame(rows, schema=old_active.schema)
            keys = ["Metadata_Batch", "plate_map_name", "well_position"] if Path(rel).name == "allele_meta_df.parquet" else ["plate", "well", "channel"]
            differences = cell_changes(replay.to_dicts(), new_active.to_dicts(), keys)
            item["replay_logically_equal"] = not differences and replay.schema == new_active.schema
            if not item["replay_logically_equal"]:
                manifest["blockers"].append(f"Derived cache replay mismatch: {rel}")
            save_json(out / "changes" / (rel + ".json"), cell_changes(old.to_dicts(), new.to_dicts(), keys))
            replay_path = out / "replayed_derived" / rel
            replay_path.parent.mkdir(parents=True, exist_ok=True)
            replay.write_parquet(replay_path)
        elif rel.endswith("oneperc_platemaps.tsv"):
            rows = tsv(before)
            for row in rows:
                for change in ledger.values():
                    old = change["before"]
                    if (row["imaging_well"] == old["well_position"] and
                        row["imaging_plate_R1"] == old.get("imaging_plate_R1") and
                        row["imaging_plate_R2"] == old.get("imaging_plate_R2")):
                        for col, (_, value) in change["edits"].items():
                            if col in FIELDS:
                                row[col] = value
            replay_path = out / "replayed_derived" / rel
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            item["replayed"] = snapshot(out, replay_path.relative_to(out), buffer.getvalue().encode())
            item["replay_logically_equal"] = rows == tsv(after)
            if not item["replay_logically_equal"]:
                manifest["blockers"].append(f"Combined TSV replay mismatch: {rel}")
            # The historical TSV contains duplicate identities; record row numbers explicitly.
            save_json(out / "changes/oneperc_platemaps.json", cell_changes(
                [dict(r, row=i) for i, r in enumerate(tsv(before))],
                [dict(r, row=i) for i, r in enumerate(tsv(after))], ["row"]))
        elif "/inputs/configs/" in rel:
            old, new = json.loads(before), json.loads(after)
            old["TC"] = ["EGFP", "eGFP"]
            old["cPC"] = [{"WT PMP22": "PMP22", "ALK T1151M": "ALK_Thr1151Met"}.get(x, x) for x in old["cPC"]]
            item["replay_logically_equal"] = old == new
            if old != new:
                manifest["blockers"].append(f"Config replay mismatch: {rel}")
            save_json(out / "changes" / (rel + ".json"), cell_changes(
                [dict(json.loads(before), file=rel)], [dict(new, file=rel)], ["file"]))
    # Live remote snapshots include actual bytes + version IDs; ETags are NOT used as SHA256.
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, connect_timeout=15,
                                        read_timeout=30, retries={"max_attempts": 2}))
    for batch in batches:
        paths = list((out / "replayed_platemaps" / batch).glob("platemap/*.txt"))
        paths.append(out / "current" / PM / batch / "barcode_platemap.csv")
        for p in sorted(paths):
            rel = Path(batch) / (Path("platemap") / p.name if p.suffix == ".txt" else Path(p.name))
            data = p.read_bytes()
            obj = s3.get_object(Bucket=BUCKET, Key=PREFIX + rel.as_posix())
            remote = obj["Body"].read()
            remote_snapshot = snapshot(out, Path("remote_before") / rel, remote)
            mirror_data = (MIRROR / rel).read_bytes()
            mirror_snapshot = snapshot(out, Path("mirror_observed") / rel, mirror_data)
            entry = {"relative_path": str(rel), "bucket": BUCKET, "key": PREFIX + rel.as_posix(),
                     "after_sha256": sha(data), "remote_before": remote_snapshot,
                     "remote_etag": obj["ETag"], "remote_version_id": obj.get("VersionId"),
                     "remote_last_modified": obj["LastModified"].isoformat(),
                     "remote_headers": {k: obj[k] for k in ["ContentType", "CacheControl", "ContentDisposition", "ContentEncoding", "ContentLanguage", "Metadata"] if k in obj},
                     "mirror_observed": mirror_snapshot, "mirror_equal": data == mirror_data,
                     "remote_equal": data == remote}
            manifest["platemaps"].append(entry)
            if data != mirror_data:
                manifest["blockers"].append(f"Mirror mismatch: {rel}")
            delimiter = "\t" if p.suffix == ".txt" else ","
            save_json(out / "changes/remote_to_corrected" / rel.with_suffix(".json"),
                      cell_changes(tsv(remote, delimiter), tsv(data, delimiter),
                                   ["well_position"] if p.suffix == ".txt" else ["Assay_Plate_Barcode"]))
    # Inspect actual outputs, not timestamps alone. This is retrospective, not launch attestation.
    run_batches = batches
    for batch in run_batches:
        barcode = pl.read_csv(out / "current" / PM / batch / "barcode_platemap.csv")
        expected = {}
        for plate, pm in barcode.select("Assay_Plate_Barcode", "Plate_Map_Name").iter_rows():
            pm_file = out / "current" / PM / batch / "platemap" / f"{pm}.txt"
            for row in tsv(pm_file.read_bytes()):
                expected[(plate, row["well_position"])] = tuple(row[c] or None for c in FIELDS)
        check = {"batch": batch, "profiles": []}
        profile_dir = ROOT / "2.snakemake_pipeline/outputs/batch_profiles" / batch
        config_path = Path("2.snakemake_pipeline/inputs/configs") / f"{batch}.json"
        config = json.loads((out / "current" / config_path).read_bytes())
        for name in ["profiles", config["pipeline"]]:
            path = profile_dir / f"{name}.parquet"
            cols = ["Metadata_Plate", "Metadata_Well"] + [f"Metadata_{c}" for c in FIELDS]
            observed = pl.scan_parquet(path).select(cols).unique().collect()
            target = expected
            if name != "profiles":
                # filter.py intentionally reassigns node_type from allele identity and config controls.
                target = {}
                for key, (symbol, allele, _) in expected.items():
                    node = "disease_wt" if symbol is not None and symbol == allele else "allele"
                    for kind in ["TC", "PC", "NC", "cPC"]:
                        if allele in config[kind]:
                            node = kind
                    target[key] = (symbol, allele, node)
            bad = [r for r in observed.iter_rows() if (r[0], r[1]) not in target or tuple(r[2:]) != target[(r[0], r[1])]]
            entry = {"path": str(path.relative_to(ROOT)), "metadata_combinations": observed.height,
                     "mismatches": len(bad), "sample_mismatches": bad[:10]}
            # Hash small metadata projections; avoid reading multi-GB morphology data unnecessarily.
            projection = observed.sort(cols).write_csv().encode()
            entry["metadata_projection"] = snapshot(out, Path("run_metadata") / batch / f"{name}.csv", projection)
            check["profiles"].append(entry)
            if bad:
                manifest["blockers"].append(f"Run annotations mismatch: {entry['path']}")
        check["classification_metrics"] = []
        analysis = ROOT / "2.snakemake_pipeline/outputs/classification_analyses" / batch / config["pipeline"]
        allowed = {values[1] for values in expected.values()} - {None}
        for filename in ["metrics.csv", "metrics_gfp_adj.csv", "metrics_control_gfp_adj.csv"]:
            path = analysis / filename
            frame = pl.read_csv(path)
            alleles = set(frame["allele_0"].drop_nulls()) | set(frame["allele_1"].drop_nulls())
            unexpected = sorted(alleles - allowed)
            check["classification_metrics"].append({"path": str(path.relative_to(ROOT)),
                "sha256": sha(path.read_bytes()), "rows": frame.height, "unexpected_alleles": unexpected})
            if unexpected:
                manifest["blockers"].append(f"Classification allele mismatch: {path.relative_to(ROOT)}")
        manifest["run_checks"].append(check)
    manifest["status"] = "audit_passed_not_published" if not manifest["blockers"] else "blocked"
    manifest["evidence_hashes"] = [{"path": str(p.relative_to(out)), "sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
                                   for p in sorted(out.rglob("*")) if p.is_file() and p.name != "status.json"]
    save_json(out / "manifest.json", manifest)
    digest = sha((out / "manifest.json").read_bytes())
    (out / "manifest.sha256").write_text(digest + "  manifest.json\n")
    save_json(out / "status.json", {"status": manifest["status"], "manifest_sha256": digest})
    print(json.dumps({"evidence_directory": str(out), "status": manifest["status"],
                      "remote_objects_different": sum(not p["remote_equal"] for p in manifest["platemaps"]),
                      "blockers": manifest["blockers"]}, indent=2))
    return manifest


def repair_combined_tsv(evidence):
    """Explicit, hash-guarded installation of the ledger-derived combined TSV only."""
    evidence = evidence.resolve()
    raw = (evidence / "manifest.json").read_bytes()
    if sha(raw) != (evidence / "manifest.sha256").read_text().split()[0]:
        raise ValueError("Evidence manifest hash mismatch")
    manifest = json.loads(raw)
    rel = "2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv"
    item = next(x for x in manifest["files"] if x["repository_path"] == rel)
    target = ROOT / rel
    proposed = (evidence / item["replayed"]["path"]).read_bytes()
    if sha(proposed) != item["replayed"]["sha256"] or sha(target.read_bytes()) != item["current"]["sha256"]:
        raise ValueError("Local or staged TSV changed since audit; rerun audit")
    # Refuse anything other than the specific omission discovered in this audit.
    delta = cell_changes([dict(r, row=i) for i, r in enumerate(tsv(target.read_bytes()))],
                         [dict(r, row=i) for i, r in enumerate(tsv(proposed))], ["row"])
    if len(delta) != 8 or any(x.get("column") != "node_type" or x["before"] != "allele" or x["after"] != "PC" for x in delta):
        raise ValueError("Expected exactly eight allele -> PC node_type corrections")
    for change in delta:
        row = tsv(proposed)[change["key"]["row"]]
        if row["gene_allele"] != "ALK_Arg1275Gln" or row["imaging_plate_R1"] != "B15A1A2P1_R1":
            raise ValueError("Unexpected correction identity")
    receipt = evidence / "local_repair_receipt.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    # Original bytes already live in current/ and are SHA256-identified by the manifest.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(proposed)
        temp_path = Path(tmp.name)
    temp_path.chmod(target.stat().st_mode & 0o777)
    temp_path.replace(target)
    save_json(receipt, {"created_utc": datetime.now(timezone.utc).isoformat(), "path": rel,
                       "before_sha256": item["current"]["sha256"], "after_sha256": sha(target.read_bytes()),
                       "changes": delta, "manifest_sha256": sha(raw)})
    print(f"Installed eight ledger-derived PC corrections: {target}. Rerun audit before publishing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / QC / "outputs/metadata_provenance" /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    parser.add_argument("--repair-combined-tsv", type=Path, metavar="EVIDENCE_DIRECTORY")
    args = parser.parse_args()
    if args.repair_combined_tsv:
        repair_combined_tsv(args.repair_combined_tsv)
    else:
        audit(args.output)
