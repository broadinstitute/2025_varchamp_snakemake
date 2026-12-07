"""Metadata-only integration preflight: no model fitting, predictions, metrics or profile writes."""
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pandas as pd
import polars as pl

EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[3]
sys.path.insert(0, str(ROOT / "2.snakemake_pipeline"))
from classification import classify_single_rep_per_plate as single
from classification import classify_multi_rep_per_plate as multi
from classification.classify_helper_func import add_control_annot, drop_low_cc_wells


class DiscardTables:
    def write_table(self, table):
        pass


def main():
    destination = EVIDENCE / "real_fold_support.json"
    if destination.exists():
        raise FileExistsError(destination)
    plan = json.loads((EVIDENCE / "run_plan.json").read_text())
    result = {"model_training_performed": False, "predictions_written": False,
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "purpose": "Exercise actual runners on actual final-cell metadata with a constant dummy predictor and no-op classifier/writer; feature support is independent of intensity values.", "batches": []}
    for job in plan["jobs"]:
        columns = ["Metadata_Plate", "Metadata_Well", "Metadata_well_position", "Metadata_plate_map_name",
                   "Metadata_gene_allele", "Metadata_symbol", "Metadata_node_type"]
        cells = pl.read_parquet(job["inputs"][0]["path"], columns=columns).to_pandas()
        cells["Cells_Count_PerSite"] = 1.0
        cells = add_control_annot(cells)
        cells = cells.loc[cells.Metadata_control.notna() & cells.Metadata_node_type.ne("TC")].reset_index(drop=True)
        log = io.StringIO()
        cells = drop_low_cc_wells(cells, job["cc_threshold"], log)
        experimental = cells.loc[~cells.Metadata_control.astype(bool)].copy()
        is_multi = job["plate_layout"] == "multi_rep"
        controls = cells.copy() if is_multi else cells.loc[cells.Metadata_control.astype(bool)].copy()
        module = multi if is_multi else single
        counter = itertools.count()
        def no_model(train, test, log):
            return (pd.Series({"Cells_Count_PerSite": 0.}),
                    pd.DataFrame({"Classifier_ID": [f"preflight-only-{next(counter)}"]}),
                    pd.DataFrame({"Label": pd.Series(dtype="int64")}))
        with patch.object(module, "classifier", side_effect=no_model):
            ctrl = module.control_group_runner_fewer_rep if is_multi else module.control_group_runner
            exp = module.experimental_runner_plate_rep if is_multi else module.experimental_runner
            ctrl(controls, DiscardTables(), log, "CellCount", strict=True)
            exp(experimental, DiscardTables(), log, "CellCount", strict=True)
        folds = pd.DataFrame([json.loads(line.removeprefix("BASELINE_FOLD "))
                              for line in log.getvalue().splitlines() if line.startswith("BASELINE_FOLD ")])
        record = {"batch": job["batch"], "selected_profile_pin": job["inputs"][0], "input_cells": len(cells),
                  "attempted_folds": len(folds), "supported_folds": int(folds.status.eq("completed").sum()),
                  "unsupported_reasons": folds.reason.dropna().value_counts().to_dict()}
        result["batches"].append(record)
        print(json.dumps(record), flush=True)
    with destination.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
