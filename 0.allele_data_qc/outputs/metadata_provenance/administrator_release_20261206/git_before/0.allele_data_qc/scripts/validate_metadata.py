"""Read-only checks of finalized well identities for B7/8/11/12/13/14/15/16.

B18/19 are explicitly deferred; deprecated construct annotations are not authoritative.

This does not establish physical clone identity or sequencing validity. Conflicting
fields are reported, never repaired by choosing one field as ground truth.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "2.snakemake_pipeline"))
from metadata_columns import DEPRECATED_METADATA_COLUMNS
PM = Path("2.snakemake_pipeline/inputs/metadata/platemaps")
BATCHES = (7, 8, 11, 12, 13, 14, 15, 16)
AMINO = "Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val".split()
SUBSTITUTION = re.compile(rf"({'|'.join(AMINO)})([1-9][0-9]*)({'|'.join(AMINO + ['Ter'])})")
WELL = re.compile(r"[A-P](0[1-9]|1[0-9]|2[0-4])")
TYPES = {"disease_wt", "allele", "TC", "PC", "NC", "cPC", "cNC"}
REQUIRED = {"plate_map_name", "well_position", "symbol", "gene_allele", "node_type"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_table(path, delimiter="\t"):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"Duplicate columns: {path}")
        rows = list(reader)
        if any(None in r or None in r.values() for r in rows):
            raise ValueError(f"Ragged table: {path}")
        return fields, rows


def row_issues(row):
    """Return (severity, rule, detail); preserve blank/QC-excluded rows as evidence."""
    issues = []
    def add(rule, detail, severity="error"):
        issues.append((severity, rule, detail))
    symbol, allele, node = (row.get(c, "") for c in ("symbol", "gene_allele", "node_type"))
    for column in sorted(DEPRECATED_METADATA_COLUMNS & row.keys()):
        add("deprecated_construct_column", column)
    if not WELL.fullmatch(row.get("well_position", "")):
        add("invalid_well", row.get("well_position", ""))
    for col in ("symbol", "gene_allele", "node_type", "well_position", "plate_map_name"):
        value = row.get(col, "")
        if value != value.strip():
            add("identity_whitespace", col)
    if node and node not in TYPES:
        add("unknown_node_type", node)
    if not allele:
        if symbol:
            add("blank_allele_with_symbol", "A nonempty symbol would survive the pipeline's null-symbol filter")
        elif node:
            add("excluded_well_retains_type", "No symbol/allele; removed before classification", "warning")
        return issues
    if not node:
        add("missing_node_type", allele)
    if not symbol:
        add("missing_symbol", allele, "warning" if node == "TC" else "error")
    elif allele != symbol and not allele.startswith(symbol + "_"):
        add("symbol_allele_disagree", f"{symbol} / {allele}")
    if symbol and allele == symbol and node == "allele":
        add("reference_marked_allele", "Pipeline recomputes disease_wt from finalized identity: " + allele, "warning")
    if node == "disease_wt" and allele != symbol:
        add("variant_marked_reference", allele)
    if "_" in allele:
        suffix = allele.split("_", 1)[1]
        if not SUBSTITUTION.fullmatch(suffix):
            add("noncanonical_or_unsupported_variant", suffix)
    return issues


def validate(root=ROOT):
    findings, files, batches = [], [], []
    def add(batch, path, well, severity, rule, detail, row=None):
        findings.append({"batch": batch, "file": str(path.relative_to(root)), "well": well,
                         "severity": severity, "rule": rule, "detail": detail,
                         "row": row})
    for number in BATCHES:
        matches = sorted((root / PM).glob(f"*_Batch_{number}"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one directory for batch {number}: {matches}")
        directory = matches[0]
        batch = directory.name
        paths = sorted((directory / "platemap").glob("*.txt"))
        if not paths:
            raise ValueError(f"No platemaps: {batch}")
        barcode = directory / "barcode_platemap.csv"
        cfg_path = root / "2.snakemake_pipeline/inputs/configs" / f"{batch}.json"
        cfg = json.loads(cfg_path.read_text())
        fields, links = read_table(barcode, ",")
        if not {"Assay_Plate_Barcode", "Plate_Map_Name"} <= set(fields):
            raise ValueError(f"Missing barcode schema: {barcode}")
        names = {p.stem for p in paths}
        for plate, count in Counter(r["Assay_Plate_Barcode"] for r in links).items():
            if not plate or count != 1:
                add(batch, barcode, "", "error", "duplicate_or_empty_barcode", plate)
        for name in sorted({r["Plate_Map_Name"] for r in links} - names):
            add(batch, barcode, "", "error", "missing_linked_platemap", name)
        for name in sorted(names - {r["Plate_Map_Name"] for r in links}):
            add(batch, barcode, "", "review", "unlinked_platemap", name)
        row_count = 0
        for path in paths:
            fields, rows = read_table(path)
            if not REQUIRED <= set(fields):
                raise ValueError(f"Missing columns in {path}: {REQUIRED - set(fields)}")
            row_count += len(rows)
            for well, count in Counter(r["well_position"] for r in rows).items():
                if count > 1:
                    add(batch, path, well, "error", "duplicate_well", str(count))
            for row in rows:
                well = row["well_position"]
                checks = row_issues(row)
                if row["plate_map_name"] != path.stem:
                    checks.append(("error", "wrong_platemap_name", row["plate_map_name"]))
                if row.get("imaging_well") and row["imaging_well"] != well:
                    checks.append(("error", "imaging_well_disagree", row["imaging_well"]))
                allele, symbol, node = (row[c] for c in ("gene_allele", "symbol", "node_type"))
                if allele:
                    # Mirror filter.py's precedence, including its lack of a cNC branch.
                    effective = "disease_wt" if symbol and symbol == allele else "allele"
                    for kind in ("TC", "PC", "NC", "cPC"):
                        if allele in cfg[kind]:
                            effective = kind
                    if node != effective:
                        checks.append(("warning", "pipeline_reassigns_node_type", f"{node} -> {effective}"))
                for severity, rule, detail in checks:
                    add(batch, path, well, severity, rule, detail, row)
        for path in [*paths, barcode, cfg_path]:
            data = path.read_bytes()
            files.append({"path": str(path.relative_to(root)), "sha256": sha(data), "bytes": len(data)})
        counts = Counter(f["rule"] for f in findings if f["batch"] == batch)
        blocked = any(f["batch"] == batch and f["severity"] in {"error", "review"} for f in findings)
        batches.append({"batch": batch, "platemaps": len(paths), "rows": row_count,
                        "status": "blocked" if blocked else "no_blockers_in_checked_rules",
                        "finding_counts": dict(sorted(counts.items()))})
    return {"status": "blocked" if any(f["severity"] in {"error", "review"} for f in findings) else "no_blockers_in_checked_rules",
            "scope": list(BATCHES), "deferred_batches": [18, 19], "files": files, "batches": batches, "findings": findings,
            "limitations": ["node_type is the type field; these files have no allele_type column.",
                "Only simple substitutions (including synonymous and Ter) have a defined naming grammar here; other forms require review.",
                "No inference of physical clone identity, transcript coordinates, clinical assertions, or sequencing validity.",
                "Blank annotation and missing source data are not repaired or assumed to pass sequencing.",
                "Historical node types and cPC roles are warnings: filter.py recomputes analytical roles from finalized labels and config.",
                "Original construct fields must be absent; no correction of final labels is inferred from their historical values."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate()
    # Exclusive creation protects prior evidence; identical inputs give identical JSON bytes.
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "batches": result["batches"]}, indent=2))
    raise SystemExit(1 if result["status"] == "blocked" else 0)
