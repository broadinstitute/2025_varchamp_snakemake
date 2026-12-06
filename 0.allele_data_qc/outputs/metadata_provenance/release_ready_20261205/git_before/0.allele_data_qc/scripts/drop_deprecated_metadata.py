"""Drop obsolete construct fields from the eight release batches, preserving all rows/labels.

Raw downloads, B18/19, shared datasets, old result profiles and image-QC caches are
never modified. Use --apply after reviewing the column list; before/after bytes and
SHA256s are saved in a NEW evidence directory before any local replacements.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import polars as pl
from validate_metadata import ROOT, PM, BATCHES, DEPRECATED_METADATA_COLUMNS, sha
from audit_metadata import snapshot, save_json, tsv


def cleaned(data):
    frame = pl.read_csv(data, separator="\t", infer_schema_length=10000)
    dropped = sorted(DEPRECATED_METADATA_COLUMNS & set(frame.columns))
    if not dropped:
        return data, []
    result = frame.drop(dropped).write_csv(separator="\t").encode()
    # No labels, well coordinates, source locations or other surviving cells may change.
    expected = [{k: v for k, v in row.items() if k not in dropped} for row in tsv(data)]
    assert tsv(result) == expected, "Column removal changed retained cells"
    return result, dropped


def run(out, apply=False):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for base in [PM, Path("0.allele_data_qc/outputs/corrected_platemaps")]:
        for batch in BATCHES:
            found = sorted((ROOT / base).glob(f"*_Batch_{batch}/platemap/*.txt"))
            if not found:
                raise ValueError(f"No platemaps: {base}, batch {batch}")
            paths.extend(found)
    untouched = sorted((ROOT / "0.allele_data_qc/inputs/platemaps").glob("*/platemap/*.txt"))
    untouched += [p for b in [18, 19] for p in (ROOT / PM).glob(f"*_Batch_{b}/**/*") if p.is_file()]
    original_hashes = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in untouched}
    manifest = {"git_baseline": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "scope": list(BATCHES), "deferred_batches": [18, 19], "files": [],
                "untouched_sha256": original_hashes, "applied": False,
                "policy": "Retain finalized symbol/gene_allele/node_type and all row identities; remove original construct annotations only."}
    for path in paths:
        before = path.read_bytes()
        after, dropped = cleaned(before)
        rel = path.relative_to(ROOT)
        manifest["files"].append({"path": str(rel), "removed_columns": dropped,
            "before": snapshot(out, Path("before") / rel, before),
            "after": snapshot(out, Path("after") / rel, after)})
    for path in [Path(__file__).resolve(), ROOT / "2.snakemake_pipeline/metadata_columns.py",
                 ROOT / "0.allele_data_qc/scripts/1_allele_seq_confirmation.ipynb"]:
        snapshot(out, Path("code") / path.relative_to(ROOT), path.read_bytes())
    save_json(out / "plan.json", manifest)
    if apply:
        # Complete preflight before the first replacement; partial failures retain all backups.
        for item in manifest["files"]:
            assert sha((ROOT / item["path"]).read_bytes()) == item["before"]["sha256"], item["path"]
        for item in manifest["files"]:
            if not item["removed_columns"]:
                continue
            target = ROOT / item["path"]
            data = (out / item["after"]["path"]).read_bytes()
            assert sha(data) == item["after"]["sha256"]
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                tmp.write(data)
                temp = Path(tmp.name)
            temp.chmod(target.stat().st_mode & 0o777)
            temp.replace(target)
        for item in manifest["files"]:
            assert sha((ROOT / item["path"]).read_bytes()) == item["after"]["sha256"]
        manifest["applied"] = True
    for rel, digest in original_hashes.items():
        assert sha((ROOT / rel).read_bytes()) == digest, f"Out-of-scope file changed: {rel}"
    manifest["evidence_hashes"] = [{"path": str(p.relative_to(out)), "sha256": sha(p.read_bytes())}
                                   for p in sorted(out.rglob("*")) if p.is_file()]
    save_json(out / "receipt.json", manifest)
    (out / "receipt.sha256").write_text(sha((out / "receipt.json").read_bytes()) + "  receipt.json\n")
    print(json.dumps({"evidence": str(out), "applied": apply, "files_changed": sum(bool(x["removed_columns"]) for x in manifest["files"])}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    run(args.output, args.apply)
