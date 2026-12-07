"""Offline regression checks for final identities and removal of original construct fields."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import polars as pl
from validate_metadata import ROOT, BATCHES, DEPRECATED_METADATA_COLUMNS, row_issues, validate
from drop_deprecated_metadata import cleaned
from utils import find_feat_cols, find_meta_cols


class SemanticTests(unittest.TestCase):
    def rules(self, **changes):
        row = dict(well_position="A01", plate_map_name="map", symbol="USP10",
                   gene_allele="USP10_Thr509Arg", node_type="allele")
        row.update(changes)
        return {rule for _, rule, _ in row_issues(row)}

    def test_substitutions_synonymous_and_stop_need_no_aa_column(self):
        self.assertEqual(self.rules(), set())
        for suffix in ["Thr509Thr", "Thr509Ter"]:
            self.assertEqual(self.rules(gene_allele="USP10_" + suffix), set())

    def test_all_deprecated_fields_refused_even_if_empty(self):
        for col in DEPRECATED_METADATA_COLUMNS:
            self.assertIn("deprecated_construct_column", self.rules(**{col: ""}))

    def test_uppercase_and_invalid_amino_acids(self):
        for suffix in ["THR509ARG", "Thr509IIe", "Thr0Arg", "Thr509Xxx"]:
            self.assertIn("noncanonical_or_unsupported_variant", self.rules(gene_allele="USP10_" + suffix))

    def test_type_and_symbol_consistency(self):
        self.assertIn("reference_marked_allele", self.rules(gene_allele="USP10"))
        self.assertIn("variant_marked_reference", self.rules(node_type="disease_wt"))
        self.assertIn("symbol_allele_disagree", self.rules(symbol="OTHER"))

    def test_exclusions_and_deferred_batches(self):
        self.assertEqual(self.rules(symbol="", gene_allele="", node_type=""), set())
        self.assertIn("blank_allele_with_symbol", self.rules(gene_allele=""))
        self.assertEqual(self.rules(symbol="eGFP", gene_allele="eGFP", node_type="TC"), set())
        self.assertEqual(BATCHES, (7, 8, 11, 12, 13, 14, 15, 16))

    def test_wells_whitespace_and_missing_batches(self):
        self.assertIn("invalid_well", self.rules(well_position="Q01"))
        self.assertIn("identity_whitespace", self.rules(gene_allele="USP10_Thr509Arg "))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "exactly one"):
                validate(Path(tmp))

    def test_cleanup_is_idempotent_and_preserves_final_tpm1_and_exclusion(self):
        original = b"well_position\tsymbol\tgene_allele\tnode_type\taa_change\nL04\tTPM1\tTPM1\tdisease_wt\tAla277Val\nG11\t\t\t\t\n"
        expected = b"well_position\tsymbol\tgene_allele\tnode_type\nL04\tTPM1\tTPM1\tdisease_wt\nG11\t\t\t\n"
        result, removed = cleaned(original)
        self.assertEqual(result, expected)
        self.assertEqual(removed, ["aa_change"])
        self.assertEqual(cleaned(result), (result, []))

    def test_notebook_uses_same_column_policy(self):
        nb = json.loads((ROOT / "0.allele_data_qc/scripts/1_allele_seq_confirmation.ipynb").read_text())
        assignments = [node for cell in nb["cells"] if cell["cell_type"] == "code"
                       for node in ast.walk(ast.parse("".join(cell["source"])))
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEPRECATED_METADATA_COLUMNS" for t in node.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(ast.literal_eval(assignments[0].value), DEPRECATED_METADATA_COLUMNS)

    def test_wt_role_export_is_exact_idempotent_and_rejects_identity_drift(self):
        nb = json.loads((ROOT / "0.allele_data_qc/scripts/1_allele_seq_confirmation.ipynb").read_text())
        nodes = [n for c in nb["cells"] if c["cell_type"] == "code"
                 for n in ast.parse("".join(c["source"])).body
                 if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WT_ROLE_CORRECTIONS" for t in n.targets))
                 or (isinstance(n, ast.FunctionDef) and n.name == "correct_wt_roles")]
        namespace = {"pl": pl}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "qc-wt-roles", "exec"), namespace)
        corrections = namespace["WT_ROLE_CORRECTIONS"]
        correct = namespace["correct_wt_roles"]
        self.assertEqual(sum(map(len, corrections.values())), 10)
        for filename, wells in corrections.items():
            rows = [dict(well_position=w, symbol=g, gene_allele=g, node_type="allele") for w, g in wells.items()]
            rows += [dict(well_position="P24", symbol="OTHER", gene_allele="OTHER", node_type=role)
                     for role in ["cPC", "cNC", "PC", "NC", "disease_wt"]]
            source = pl.DataFrame(rows)
            result = correct(source, filename)
            self.assertEqual(result.drop("node_type").to_dicts(), source.drop("node_type").to_dicts())
            self.assertEqual(result["node_type"].to_list(), ["disease_wt"] * len(wells) + ["cPC", "cNC", "PC", "NC", "disease_wt"])
            self.assertEqual(correct(result, filename).to_dicts(), result.to_dicts())
            self.assertEqual(correct(source, "unrelated.txt").to_dicts(), source.to_dicts())
            for column, value in [("gene_allele", "WRONG_Ala1Val"), ("symbol", "WRONG"), ("node_type", "cPC")]:
                bad = source.with_columns(pl.when(pl.col("well_position").is_in(list(wells))).then(pl.lit(value)).otherwise(pl.col(column)).alias(column))
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    correct(bad, filename)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                correct(source.slice(1), filename)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                correct(pl.concat([source, source.head(1)]), filename)
        issues = row_issues(dict(well_position="B23", plate_map_name="map", symbol="SHOC2", gene_allele="SHOC2", node_type="allele"))
        self.assertIn(("error", "reference_marked_allele", "WT role must be correct before unpruned profile export: SHOC2"), issues)

    def test_annotation_and_feature_guards_cover_legacy_inputs(self):
        spec = importlib.util.spec_from_file_location("annotation_test", ROOT / "2.snakemake_pipeline/preprocess/annotate.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            profile = pd.DataFrame({"Metadata_Well": ["L04"], "Cells_Test": [2.5], "Metadata_aa_change": ["obsolete"]})
            profile.to_parquet(tmp / "in.parquet", index=False)
            (tmp / "map.txt").write_text("well_position\tsymbol\tgene_allele\tnode_type\taa_change\tccsb_mutation_id\nL04\tTPM1\tTPM1\tdisease_wt\tAla277Val\t123\n")
            module.annotate_with_platemap(tmp / "in.parquet", tmp / "map.txt", tmp / "out.parquet")
            frame = pd.read_parquet(tmp / "out.parquet")
            self.assertEqual(frame["Metadata_gene_allele"].tolist(), ["TPM1"])
            self.assertEqual(frame["Cells_Test"].tolist(), [2.5])
            self.assertNotIn("Metadata_aa_change", frame)
            self.assertNotIn("Metadata_ccsb_mutation_id", frame)
        legacy = pd.DataFrame(columns=["Metadata_symbol", "Cells_Test", "Label"] +
                              list(DEPRECATED_METADATA_COLUMNS) + ["Metadata_" + c for c in DEPRECATED_METADATA_COLUMNS])
        self.assertEqual(find_feat_cols(legacy), ["Cells_Test", "Label"])
        self.assertEqual(find_meta_cols(legacy), ["Metadata_symbol"])


if __name__ == "__main__":
    unittest.main()
