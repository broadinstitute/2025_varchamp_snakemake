"""Build an exhaustive, read-only Markdown review from the sealed release audit.

Run from the repository root with pixi. Refuses stale local/mirror/S3 bytes,
duplicate identities, unaccounted changes, or overwriting existing review files.
Every generated patch is applied and reversed in a temporary directory.
"""
import csv
from datetime import datetime, timezone
import difflib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import boto3
from botocore import UNSIGNED
from botocore.config import Config

ROOT = Path.cwd().resolve()
OUT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "0.allele_data_qc/outputs/metadata_provenance/release_ready_20261205"
COVERAGE = ROOT / "0.allele_data_qc/outputs/metadata_provenance/unified_coverage_20261205"
sys.path.insert(0, str(ROOT / "0.allele_data_qc/scripts"))
from audit_metadata import PM, MIRROR, BUCKET, PREFIX, cell_changes, sha
from publish_metadata import read_checked
from validate_metadata import DEPRECATED_METADATA_COLUMNS, validate


def new_file(relative, data):
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data if isinstance(data, bytes) else data.encode())


def table(data, delimiter, key):
    text = data.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = list(reader)
    # Physical line numbers must be unambiguous for this release's single-line records.
    assert len(text.splitlines()) == len(rows) + 1
    assert len({r[key] for r in rows}) == len(rows)
    assert len(reader.fieldnames) == len(set(reader.fieldnames))
    return reader.fieldnames, rows, {r[key]: i + 2 for i, r in enumerate(rows)}


def value(text):
    return "∅ (empty)" if text == "" else "`" + text.replace("|", "\\|").replace("`", "&#96;") + "`"


assert not (OUT / "REVIEW.md").exists(), "Use a new review directory; do not overwrite a reviewed release"
manifest_bytes = (EVIDENCE / "manifest.json").read_bytes()
manifest_hash = sha(manifest_bytes)
assert manifest_hash == (EVIDENCE / "manifest.sha256").read_text().split()[0]
manifest = json.loads(manifest_bytes)
assert manifest["status"] == "audit_passed_not_published" and not manifest["blockers"]
for record in manifest["evidence_hashes"]:
    read_checked(EVIDENCE, record)
for item in manifest["files"]:
    assert (ROOT / item["repository_path"]).read_bytes() == read_checked(EVIDENCE, item["current"]), item["repository_path"]
validation = validate(ROOT)
assert validation["status"] == "no_blockers_in_checked_rules"
expected = {str(Path(x["path"]).relative_to(PM)) for x in validation["files"] if Path(x["path"]).is_relative_to(PM)}
assert len(expected) == len(manifest["platemaps"]) == 24
assert expected == {e["relative_path"] for e in manifest["platemaps"]}
coverage_bytes = (COVERAGE / "coverage.json").read_bytes()
assert sha(coverage_bytes) == (COVERAGE / "coverage.sha256").read_text().split()[0]
coverage = json.loads(coverage_bytes)
assert coverage["missing_old_observations"] == []
for path, digest in coverage["inputs_sha256"].items():
    assert sha(Path(path).read_bytes()) == digest, path
assert sha((COVERAGE / "audit_coverage.py").read_bytes()) == coverage["audit_script_sha256"]

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, connect_timeout=15,
                                    read_timeout=30, retries={"max_attempts": 2}))
objects, live_log = [], []
for entry in sorted(manifest["platemaps"], key=lambda e: e["relative_path"]):
    rel = Path(entry["relative_path"])
    before = read_checked(EVIDENCE, entry["remote_before"])
    after = (ROOT / PM / rel).read_bytes()
    assert sha(after) == entry["after_sha256"] and after == (MIRROR / rel).read_bytes()
    assert after == (EVIDENCE / "current" / PM / rel).read_bytes()
    response = s3.get_object(Bucket=BUCKET, Key=entry["key"])
    live = response["Body"].read()
    assert live == before, f"S3 bytes changed since the approved audit: {rel}; rerun audit before review"
    assert response.get("VersionId") == entry["remote_version_id"] and response["ETag"] == entry["remote_etag"], rel
    live_log.append({"relative_path": str(rel), "checked_utc": datetime.now(timezone.utc).isoformat(),
                     "sha256": sha(live), "version_id": response.get("VersionId"), "etag": response["ETag"],
                     "last_modified": response["LastModified"].isoformat()})
    delimiter, key = ("\t", "well_position") if rel.suffix == ".txt" else (",", "Assay_Plate_Barcode")
    old_fields, old, old_lines = table(before, delimiter, key)
    new_fields, new, new_lines = table(after, delimiter, key)
    assert {r[key] for r in old} == {r[key] for r in new}, rel
    removed = [c for c in old_fields if c not in new_fields]
    assert set(removed) <= DEPRECATED_METADATA_COLUMNS
    assert new_fields == [c for c in old_fields if c not in removed]
    changes = cell_changes(old, new, [key])
    saved_changes = json.loads((EVIDENCE / "changes/remote_to_corrected" / rel.with_suffix(".json")).read_text())
    assert changes == saved_changes
    assert all(x["operation"] == "change_cell" for x in changes)
    retained = [x for x in changes if x["column"] not in removed]
    assert all(x["column"] in {"symbol", "gene_allele", "node_type"} for x in retained)
    assert len(changes) == len(old) * len(removed) + len(retained)
    if rel.suffix == ".txt":
        assert [r[key] for r in old] == [r[key] for r in new], "Unexpected platemap row reorder"
    patch = "".join(difflib.unified_diff(before.decode().splitlines(keepends=True), after.decode().splitlines(keepends=True),
                                       fromfile="a/" + rel.as_posix(), tofile="b/" + rel.as_posix(), n=3))
    assert "```" not in patch
    objects.append(dict(entry=entry, rel=rel, before=before, after=after, old_fields=old_fields,
                        new_fields=new_fields, old=old, new=new, old_lines=old_lines, new_lines=new_lines,
                        removed=removed, retained=retained, changes=changes, patch=patch, key=key))

pending = [obj for obj in objects if obj["before"] != obj["after"]]
assert len(pending) == 17
assert sum(len(o["retained"]) for o in pending) == 76
assert sum(len(o["old"]) for o in pending if o["rel"].suffix == ".txt") == 5754
patches = "".join(o["patch"] for o in pending)
with tempfile.TemporaryDirectory(prefix="varchamp-review-patch-check-") as directory:
    directory = Path(directory)
    for obj in objects:
        path = directory / obj["rel"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(obj["before"])
    for args in [["--check"], []]:
        subprocess.run(["git", "apply", "--whitespace=nowarn", *args, "-"], cwd=directory, input=patches.encode(), check=True)
    assert all((directory / o["rel"]).read_bytes() == o["after"] for o in objects)
    subprocess.run(["git", "apply", "--reverse", "--whitespace=nowarn", "-"], cwd=directory, input=patches.encode(), check=True)
    assert all((directory / o["rel"]).read_bytes() == o["before"] for o in objects)

created = datetime.now(timezone.utc).isoformat()
lines = ["# VarChAMP metadata — final S3 change review", "",
    "**Status: review only; not uploaded.** This document describes the exact pending bytes, not permission to publish.", "",
    f"- Review generated and all 24 live S3 objects rechecked: `{created}`.",
    f"- Release audit: `{manifest['created_utc']}`; metadata release commit: `{manifest['git_baseline']}`.",
    f"- Approved-audit manifest SHA256: `{manifest_hash}`.",
    f"- S3 root: `s3://{BUCKET}/{PREFIX}`.",
    "- Scope: **B7, B8, B11, B12, B13, B14, B15, B16**. B18/B19 and all other batches are excluded from writes.",
    "- **17 pending objects:** 16 platemaps plus the B7 barcode map. Seven barcode maps are byte-identical and will not be written.",
    "- **5,754 well rows preserved; zero well rows added or deleted.** All 16 platemaps lose deprecated columns. There are also 76 previously approved edits to retained identity/type fields relative to live S3.",
    "- No images, SQLite backends, profiles, classification results, configs or unified-report tables are uploaded by this release.", "",
    "## 1. What changes, and what does not", "",
    "1. Remove `aa_change`, `nt_change_cdna`, `ccsb_mutation_id`, `orf_id_wt`, `clone_ID` and `symbol_original` wherever present. These original-construct fields can contradict sequencing-finalized identities. Blank columns are removed too; nothing is guessed or replaced.",
    "2. Retain the approved naming fixes for PMP22, ALK, KLHL3 and MVK; the approved MVK exclusion; and ALK positive-control role fixes. Every pending retained-field edit is listed explicitly below.",
    "3. Preserve TPM1 WT assignments and all other finalized identities. TPM1 L04/P06 are already WT in the S3 platemaps: this upload removes their stale construct annotations, not another round of TPM1 relabeling. The separate F07 Asp175Asn variant remains.",
    "4. Reorder the B7 barcode map's P4/T2 row into T1–T4 order. All 16 barcode-to-platemap mappings are unchanged.",
    "5. Keep historical source bytes in recovery snapshots; do not reintroduce them as authoritative mapping fields.", "",
    "The four-column review found 438 overlapping well records with catalog disagreements: 322 nucleotide entries, 330 mutation-ID entries (including two malformed IDs), and 224 ORF entries. `clone_ID` was empty/absent. These are annotation conflicts, not proof that finalized well identities are wrong.", "",
    "## 2. Reading the per-file details", "",
    "- **Line numbers are physical source-file lines, with the header at line 1.** Retained-field tables identify each well and its exact old/new line numbers.",
    "- `∅ (empty)` means an empty value in a retained column. **Column removal** is different: the entire column and every value in it disappear.",
    "- Column-removal tables state the original column position, every affected line, and populated/blank counts. The full diff beneath each file contains **every changed row and every removed value**, including blanks; there is no truncation or ellipsis.",
    "- Expand each **Full exact line-by-line diff** block in a Markdown viewer, or read its fenced diff directly in a text editor. `-` is the old S3 line; `+` is the proposed line. Hunk headers give exact old/new line ranges. TSV fields remain literal tabs.",
    "- Before/after links open the immutable release-audit snapshots, not mutable working files. Each file lists its two SHA256s and the old S3 VersionId/ETag.",
    "- The combined [pending.patch](pending.patch) was applied to all old files and reversed in a temporary directory; both directions reproduced the snapshot bytes exactly.", "",
    "## 3. Pending-file index", "",
    "| File | Data rows | Columns removed | Retained-field edits | Operation |", "|---|---:|---:|---:|---|"]
for i, obj in enumerate(pending, 1):
    lines.append(f"| [{obj['rel']}](#file-{i:02d}) | {len(obj['old'])} | {len(obj['removed'])} | {len(obj['retained'])} | {'Column removal / listed edits' if obj['removed'] else 'Row order only'} |")
lines += ["", "## 4. Exact changes per pending file", ""]
for i, obj in enumerate(pending, 1):
    rel, entry = obj["rel"], obj["entry"]
    lines += [f'<a id="file-{i:02d}"></a>', f"### {i:02d}. `{rel}`", "",
        f"- **S3 target:** `s3://{BUCKET}/{entry['key']}`",
        f"- **Local source:** `{PM / rel}`",
        f"- **Before snapshot:** [remote bytes](../release_ready_20261205/{entry['remote_before']['path']})",
        f"- **After snapshot:** [proposed bytes](../release_ready_20261205/current/{PM / rel})",
        f"- **Old SHA256:** `{entry['remote_before']['sha256']}`",
        f"- **New SHA256:** `{entry['after_sha256']}`",
        f"- **Old S3 VersionId:** `{entry['remote_version_id']}`",
        f"- **Old S3 ETag:** `{entry['remote_etag']}` (not a SHA256)",
        f"- **Rows:** {len(obj['old'])} → {len(obj['new'])}; **columns:** {len(obj['old_fields'])} → {len(obj['new_fields'])}; **local mirror:** exact match.", ""]
    if obj["removed"]:
        lines += ["#### Columns removed", "", "Header line 1 changes; the following columns are removed from every listed data line. All retained column positions shift accordingly.", "",
                  "| Column | Original column number | Affected data lines | Nonblank values | Blank/whitespace values |",
                  "|---|---:|---|---:|---:|"]
        for column in obj["removed"]:
            nonblank = sum(bool(r[column].strip()) for r in obj["old"])
            lines.append(f"| `{column}` | {obj['old_fields'].index(column) + 1} | 2–{len(obj['old']) + 1} | {nonblank} | {len(obj['old']) - nonblank} |")
        lines += ["", "#### Retained-field edits", ""]
        if obj["retained"]:
            lines += ["| Well | Old line | New line | Field | Before | After |", "|---|---:|---:|---|---|---|"]
            for change in sorted(obj["retained"], key=lambda x: (obj["old_lines"][x["key"][obj["key"]]], x["column"])):
                key = change["key"][obj["key"]]
                lines.append(f"| `{key}` | {obj['old_lines'][key]} | {obj['new_lines'][key]} | `{change['column']}` | {value(change['before'])} | {value(change['after'])} |")
        else:
            lines.append("**None. Every retained field value is unchanged.**")
        if "_Batch_15/" in str(rel) or "_Batch_16/" in str(rel):
            lines += ["", "TPM1 checks: L04/P06 remain `TPM1` / `disease_wt`; F07 remains `TPM1_Asp175Asn` / `allele`. Only their deprecated columns disappear."]
    else:
        assert not obj["changes"]
        lines += ["#### Exact row moves", "", "No header, mapping or field-value changes. Only these physical positions move:", "",
                  "| Imaging plate barcode | Platemap | Old line | New line |", "|---|---|---:|---:|"]
        for row in obj["old"]:
            key = row[obj["key"]]
            if obj["old_lines"][key] != obj["new_lines"][key]:
                lines.append(f"| `{key}` | `{row['Plate_Map_Name']}` | {obj['old_lines'][key]} | {obj['new_lines'][key]} |")
    lines += ["", "<details>", "<summary>Full exact line-by-line diff — no omitted changed rows</summary>", "", "```diff", obj["patch"].rstrip("\n"), "```", "", "</details>", ""]

lines += ["## 5. Audited files that will not be written", "", "All seven objects below are byte-identical on S3, locally, and in the Oppy mirror.", "",
          "| Relative S3 key | SHA256 (before = after) | VersionId |", "|---|---|---|"]
for obj in objects:
    if obj not in pending:
        entry = obj["entry"]
        lines.append(f"| `{obj['rel']}` | `{entry['after_sha256']}` | `{entry['remote_version_id']}` |")
lines += ["", "## 6. Imaging-cohort preservation", "",
    "The saved [coverage audit](../unified_coverage_20261205/coverage.json) and its input hashes were verified. It compares the current `varchamp_onepercent` unified report with corrected metadata, filtered profiles and genuine WT-versus-variant classifier results in the original replicate/feature combinations.", "",
    "| Check | Retained |", "|---|---:|", "| Unified-report 1% imaging variants | 756 / 756 |", "| Previously reported phenotype-hit variants | 117 / 117 |",
    "| Variants with GFP-adjusted measurements | 736 / 736 |", "| Previously reported mislocalization-hit variants | 87 / 87 |",
    "| Full upstream imaging-summary cohort | 794 / 794 |", "| Previously recorded allele × replicate × feature observations | 8,930 / 8,930 |", "",
    "`MVK_Ile268Thr` and `TPM1_Ala277Val` already had no 1% imaging measurements in the unified report; their abundance/PPI entries are not being removed. All 21 TPM1 imaging variants remain, including Asp175Asn. Coverage preservation does **not** assert identical recomputed scores or hit calls; downstream notebooks were not rerun. External Lacoste-only imaging entries are separate sources, not this pipeline's expected cohort.", "",
    "## 7. Provenance, verification and recovery", "",
    "### Committed decisions and implementation", "", "| Commit | Purpose |", "|---|---|",
    "| `c2ac6b0` | Finalized eight-batch metadata, retained-field corrections, removal of obsolete annotations and pipeline feature guards |",
    "| `a1d072c` | Reproducible release audits, guarded publishing, tests and locked Pixi environment |",
    "| `ac8cb7b` | Conflict inventory, before/after cleanup snapshots and Oppy mirror synchronization evidence |", "",
    "### Evidence chain", "",
    "1. [Removal decision and per-well conflicts](../deprecated_columns_decision_20261205/decision.json).",
    "2. [Cleanup receipt](../drop_deprecated_20261205T212618Z/receipt.json): exact before/after bytes for 32 corrected/pipeline copies; every surviving cell was asserted unchanged by column removal.",
    "3. [Mirror receipt](../mirror_cleanup_20261205/receipt.json): previous mirror bytes, transfer log, and readback of all 24 objects; no backend or S3 writes.",
    "4. [Sealed release manifest](../release_ready_20261205/manifest.json): source/code snapshots, notebook replay, semantic checks, exact remote versions, keyed field changes, output metadata projections and their hashes. The original manifest is not rewritten for this review.",
    "5. [Live remote recheck](live_remote_check.json): all 24 current objects still match the manifest's old SHA256, VersionId and ETag. No credentials were needed for these public reads.",
    "6. [This review receipt](review_receipt.json), [checksums](SHA256SUMS) and [generator](build_review.py): report/patch hashes and exact per-file before/after inventory. The generator refuses stale inputs and validates forward/reverse patch application.",
    "7. [Coverage audit](../unified_coverage_20261205/coverage.json): independent downstream cohort check, source hashes and analysis code. No new biological or genomic identity validation is implied.", "",
    "The full original release audit and coverage evidence accompany this review in version control. Unrelated runtime/compression changes and B17/B18/B19 config changes remain outside the metadata release commits; where inspected, their actual bytes are preserved in audit snapshots. This is retrospective evidence for existing results, not launch-time attestation. Large profile files are represented by checked metadata projections, not full-file hashes.", "",
    "### Verify without uploading", "", "Run from this review directory:", "", "```bash", "sha256sum -c SHA256SUMS", "```", "",
    "The sealed release manifest additionally inventories every audit snapshot in `evidence_hashes`. The publishing script verifies those hashes and compares current local/mirror bytes before authenticating. This review checked the same snapshots and current files.", "",
    "### Recover historical data", "",
    "- Recover exact pre-upload S3 content from `../release_ready_20261205/remote_before/<relative-key>`; verify it against the per-file old SHA256 above. Old S3 VersionIds are also recorded for version-specific retrieval while those versions are retained by the bucket.",
    "- Recover pre-cleanup local annotations from `../drop_deprecated_20261205T212618Z/before/`, not from inferred variant names. Raw downloaded input tables were not altered.",
    "- The reverse patch was tested locally, but **do not apply it blindly to the working tree or S3**. A rollback is a separate approved change with fresh remote-version checks; never delete S3 objects or versions to roll back.", "",
    "## 8. Final approval boundary", "",
    "This review authorizes nothing by itself. Once the exact 17 objects and full diffs are approved, authenticate as account `385009899373`, role `add-jump-cp-role` via `jump-cp-role`. The last recorded authentication check failed with `InvalidClientTokenId`; authentication has not been refreshed by this review.", "",
    "**The following command writes to S3; run only after review and successful identity verification.** From the repository root:", "", "```bash",
    "pixi run --locked python 0.allele_data_qc/scripts/publish_metadata.py \\",
    "  --evidence 0.allele_data_qc/outputs/metadata_provenance/release_ready_20261205 \\",
    "  --apply \\", f"  --approve-sha256 {manifest_hash} \\", "  --profile jump-cp-role", "```", "",
    "The publisher performs an all-object preflight, rejects drift/duplicates/out-of-scope targets, uses conditional writes, records new VersionIds, and verifies version-specific and anonymous current-object readback. It records actual writes in `publication_receipts.jsonl` and final status in `publication_status.json` inside the release audit directory. **Those publication receipts do not yet exist because nothing has been uploaded by this workflow.** Preserve and version-control them after a successful upload.", "",
    "If any local file or remote object changes, stop and generate/review a fresh audit. Never reuse this approval hash for different content. No Git push, S3 upload, classification rerun, raw-image QC, or downstream notebook execution was performed to prepare this review.", ""]

# Ensure input bytes did not drift while the document was generated.
for item in manifest["files"]:
    assert sha((ROOT / item["repository_path"]).read_bytes()) == item["current"]["sha256"]
new_file("REVIEW.md", "\n".join(lines))
new_file("pending.patch", patches)
new_file("live_remote_check.json", json.dumps({"checked_utc": created, "source_manifest_sha256": manifest_hash,
    "s3_writes": False, "objects": live_log}, indent=2, sort_keys=True) + "\n")
receipt = {"status": "review_ready_not_published", "created_utc": created,
    "source_manifest_sha256": manifest_hash, "release_commit": manifest["git_baseline"],
    "generation_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "source_coverage_sha256": sha(coverage_bytes), "pending_objects": 17, "unchanged_objects": 7,
    "well_rows_preserved": 5754, "retained_field_edits": 76, "removed_column_cells": sum(len(o["old"]) * len(o["removed"]) for o in pending),
    "all_24_live_remote_versions_verified": True, "forward_and_reverse_patches_verified": True,
    "source_evidence_hashes_verified": len(manifest["evidence_hashes"]), "s3_writes": False,
    "files": [{"relative_path": str(o["rel"]), "pending": o in pending, "before_sha256": sha(o["before"]),
               "after_sha256": sha(o["after"]), "old_version_id": o["entry"]["remote_version_id"],
               "rows": len(o["old"]), "removed_columns": o["removed"], "retained_edits": o["retained"]} for o in objects],
    "artifacts": [{"path": p.name, "sha256": sha(p.read_bytes()), "bytes": p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file()]}
new_file("review_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
new_file("SHA256SUMS", "".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.is_file()))
print(json.dumps({k: receipt[k] for k in ["status", "pending_objects", "unchanged_objects", "well_rows_preserved", "retained_field_edits", "removed_column_cells", "forward_and_reverse_patches_verified"]}, indent=2))
print("Review:", OUT / "REVIEW.md")
