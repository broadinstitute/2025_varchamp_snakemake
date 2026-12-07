"""Reproduce the removal decision from immutable pre-cleanup snapshots; no metadata edits.

Counts describe disagreements with catalog identities, not physical-clone errors.
Numeric mutation IDs use mut_id; CCSBVarC identifiers use ccsb_mutation_id.
ORFs are compared with gene symbols, not with a variant's particular ORF choice.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import polars as pl
from validate_metadata import ROOT, BATCHES, sha

ARCHIVE = ROOT / "0.allele_data_qc/outputs/metadata_provenance/drop_deprecated_20261205T212618Z"
SOURCE = ROOT / "0.allele_data_qc/inputs/allele_seq_confirm/VarChAMP_Allele_Collection_1Perc_ClinVar_dbNSFP_pLDDT_RSA_G2P_OMIM_MOI.parquet"
COLUMNS = ["nt_change_cdna", "ccsb_mutation_id", "orf_id_wt", "clone_ID"]


def number(value):
    text = str(value).strip() if value is not None else ""
    try:
        decimal = Decimal(text)
        return str(int(decimal)) if decimal.is_finite() and decimal == decimal.to_integral_value() else text
    except InvalidOperation:
        return text


def nucleotide(value):
    return str(value or "").strip().removeprefix("c.").replace(" ", "")


def inspect():
    receipt_bytes = (ARCHIVE / "receipt.json").read_bytes()
    assert sha(receipt_bytes) == (ARCHIVE / "receipt.sha256").read_text().split()[0]
    receipt = json.loads(receipt_bytes)
    sources = [item["before"] for item in receipt["files"]
               if item["path"].startswith("2.snakemake_pipeline/inputs/metadata/platemaps/")]
    assert len(sources) == 16
    for record in sources:
        assert sha((ARCHIVE / record["path"]).read_bytes()) == record["sha256"]
    assert number("201834.0") == "201834" and number("1.5") == "1.5"
    assert number("CCSBVarC000001") == "CCSBVarC000001"
    assert nucleotide(" c.1138C>T ") == "1138C>T"
    catalog_bytes = SOURCE.read_bytes()
    catalog = pl.read_parquet(catalog_bytes, columns=["symbol", "gene_variant", "nt_change", "orf_id", "mut_id", "ccsb_mutation_id"])
    byallele, byid, byorf = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in catalog.iter_rows(named=True):
        if row["nt_change"]:
            byallele[row["gene_variant"]].add(nucleotide(row["nt_change"]))
        if row["orf_id"] is not None:
            byorf[number(row["orf_id"])].add(row["symbol"])
        if row["ccsb_mutation_id"]:
            byid[row["ccsb_mutation_id"]].add(row["gene_variant"])
        if row["mut_id"] is not None:
            byid[number(row["mut_id"])].add(row["gene_variant"])
    counts = {c: Counter() for c in COLUMNS}
    conflicts, unknown = {c: [] for c in COLUMNS}, {c: [] for c in COLUMNS}
    bybatch, union = {}, {}
    for batch in BATCHES:
        batch_counts = {c: Counter() for c in COLUMNS}
        wells = set()
        paths = sorted((ARCHIVE / item["path"] for item in sources
                        if f"_Batch_{batch}/" in item["path"]))
        assert paths, batch
        for path in paths:
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            for row in rows:
                allele, symbol = row["gene_allele"], row["symbol"]
                for column in COLUMNS:
                    value, expected = row.get(column, "").strip(), []
                    if not value:
                        status = "empty_or_absent"
                    elif not allele or not symbol:
                        status = "excluded_or_unassigned_well"
                    elif column == "clone_ID":
                        status = "unverifiable"
                    elif column == "nt_change_cdna":
                        expected = sorted(byallele[allele])
                        if allele == symbol:
                            status = "reference_with_mutation_annotation"
                        elif not expected:
                            status = "not_in_catalog"
                        else:
                            status = "matches_catalog" if nucleotide(value) in expected else "catalog_mismatch"
                    elif column == "ccsb_mutation_id":
                        key = number(value)
                        expected = sorted(byid[key])
                        if not (key.startswith("CCSBVarC") or key.isdigit()):
                            status = "malformed_id"
                        elif not expected:
                            status = "not_in_catalog"
                        else:
                            status = "matches_catalog" if allele in expected else "catalog_mismatch"
                    else:
                        expected = sorted(byorf[number(value)])
                        status = "not_in_catalog" if not expected else ("matches_catalog" if symbol in expected else "catalog_mismatch")
                    counts[column][status] += 1
                    batch_counts[column][status] += 1
                    entry = dict(batch=batch, map=path.stem, well=row["well_position"], allele=allele,
                                 symbol=symbol, value=value, catalog_matches=expected, status=status)
                    if status in {"catalog_mismatch", "reference_with_mutation_annotation", "malformed_id"}:
                        wells.add((path.stem, row["well_position"]))
                        conflicts[column].append(entry)
                    elif status in {"not_in_catalog", "unverifiable"}:
                        unknown[column].append(entry)
        bybatch[batch], union[batch] = batch_counts, len(wells)
    assert all(sum(count.values()) == 5754 for count in counts.values())
    assert {c: len(conflicts[c]) for c in COLUMNS} == dict(zip(COLUMNS, [322, 330, 224, 0]))
    assert sum(union.values()) == 438
    return dict(scope=list(BATCHES), deferred_batches=[18, 19], rows=5754,
                source=str(SOURCE.relative_to(ROOT)), source_sha256=sha(catalog_bytes),
                archive=str(ARCHIVE.relative_to(ROOT)), receipt_sha256=sha(receipt_bytes), snapshots=sources,
                counts=counts, by_batch=bybatch, wells_with_any_conflict=union,
                conflicts=conflicts, unverifiable=unknown,
                limitation="Catalog disagreement is not proof that a finalized well identity is incorrect; historical sequencing reassignments explain many cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect()
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": result["rows"], "conflicts": {c: len(v) for c, v in result["conflicts"].items()},
                      "wells_with_any_conflict": sum(result["wells_with_any_conflict"].values())}, indent=2))
