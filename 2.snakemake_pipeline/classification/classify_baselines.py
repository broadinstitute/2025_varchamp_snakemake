"""Add-on XGBoost baselines; reuse existing folds, control policy and metric calculation.

Intensity = normalized Cells_Intensity_MeanIntensity_{GFP,DNA,AGP,Mito}.
Morph/ALL combine only three/four mean intensities, not morphology descriptors.
CellCount = post-QC cells per (Plate, ImageNumber), broadcast to those cells,
matching mislocus-paper/analyses/baselines/make_baseline_payloads.py. It is a
cell-weighted site-count baseline, not a well-level abundance significance test;
zero-cell sites are absent. Existing plate/well holdouts keep sites disjoint.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import find_meta_cols
from launch_provenance import digest_file
from classification.classify_helper_func import (
    BASELINE_FEATURES, INTENSITY_COLUMNS, add_control_annot, drop_low_cc_wells,
)
from classification.classify_single_rep_per_plate import experimental_runner, control_group_runner
from classification.classify_multi_rep_per_plate import experimental_runner_plate_rep, control_group_runner_fewer_rep
from classification.analysis import calculate_class_metrics

KEY = ["Metadata_Plate", "Metadata_well_position", "Metadata_ImageNumber", "Metadata_ObjectNumber"]
SITE = ["Metadata_Plate", "Metadata_ImageNumber"]


def load_baselines(input_path, input_path_orig):
    """Keep final cells/metadata; rescue missing intensity columns by unique cell key."""
    selected = pl.scan_parquet(input_path)
    present = [c for c in INTENSITY_COLUMNS.values() if c in selected.columns]
    cells = selected.select(find_meta_cols(selected) + present).collect().to_pandas()
    if cells.empty or cells[KEY].isna().any().any() or cells.duplicated(KEY).any():
        raise ValueError("Empty profiles or missing/duplicate final cell keys")
    missing = [c for c in INTENSITY_COLUMNS.values() if c not in present]
    if missing:
        full = pl.read_parquet(input_path_orig, columns=KEY + missing).to_pandas()
        if full[KEY].isna().any().any() or full.duplicated(KEY).any():
            raise ValueError("Missing/duplicate unpruned cell keys")
        cells = cells.merge(full, on=KEY, how="left", validate="one_to_one", sort=False)
    if not np.isfinite(cells[list(INTENSITY_COLUMNS.values())].to_numpy()).all():
        raise ValueError("Unmatched cells or nonfinite baseline intensities")
    if cells.groupby(SITE)["Metadata_well_position"].nunique().gt(1).any():
        raise ValueError("An imaging site spans multiple wells")
    cells["Cells_Count_PerSite"] = cells.groupby(SITE)["Metadata_ObjectNumber"].transform("size").astype(float)
    return cells, missing


def run_baselines(input_path, input_path_orig, output_dir, plate_layout, cc_threshold=20):
    if plate_layout not in {"single_rep", "multi_rep"}:
        raise ValueError("Unknown plate layout")
    if cc_threshold < 1:
        raise ValueError("Cell count threshold must be positive")
    # The shared metrics reader obtains batch identity from this path convention.
    batch = Path(input_path).parent.name
    if "Batch_" not in batch or not batch.split("Batch_")[-1].isdigit():
        raise ValueError("Input must be inside its named Batch_N directory")
    output_dir = Path(output_dir) / batch
    output_dir.mkdir(parents=True, exist_ok=False)
    cells, rescued = load_baselines(input_path, input_path_orig)
    n_input = len(cells)
    cells = add_control_annot(cells)
    cells = cells.loc[cells.Metadata_control.notna()].copy()
    cells = cells.loc[cells.Metadata_node_type.ne("TC")].reset_index(drop=True)
    info_path = output_dir / "classifier_info_baselines.csv"
    pred_path = output_dir / "predictions_baselines.parquet"
    schema = pa.schema([
        ("Classifier_ID", pa.string()), ("CellID", pa.string()), ("Label", pa.int64()),
        ("Prediction", pa.float32()), ("Metadata_Feature_Type", pa.string()), ("Metadata_Control", pa.bool_()),
    ])
    importance, infos = [], []
    with (output_dir / "classify_baselines.log").open("x") as log, pq.ParquetWriter(pred_path, schema) as writer:
        cells = drop_low_cc_wells(cells, cc_threshold, log)
        experimental = cells.loc[~cells.Metadata_control.astype(bool)].copy()
        controls = cells.loc[cells.Metadata_control.astype(bool)].copy() if plate_layout == "single_rep" else cells.copy()
        for feature in BASELINE_FEATURES:
            if plate_layout == "single_rep":
                results = [
                    control_group_runner(controls, writer, log, feature, strict=True),
                    experimental_runner(experimental, writer, log, feature, strict=True),
                ]
            else:
                results = [
                    control_group_runner_fewer_rep(controls, writer, log, feature, strict=True),
                    experimental_runner_plate_rep(experimental, writer, log, feature, strict=True),
                ]
            for feats, info in results:
                if info.empty:
                    raise ValueError(f"No baseline comparisons for {feature}")
                importance.append(feats)
                infos.append(info)
    with (output_dir / "classify_baselines.log").open() as log:
        folds = pd.DataFrame([json.loads(line.removeprefix("BASELINE_FOLD "))
                              for line in log if line.startswith("BASELINE_FOLD ")])
    folds.to_csv(output_dir / "fold_eligibility.csv", index=False)
    groups = folds.groupby(["comparison", "fold", "Metadata_Control"])
    if (not groups.Metadata_Feature_Type.agg(set).map(lambda x: x == set(BASELINE_FEATURES)).all()
            or not groups.size().eq(len(BASELINE_FEATURES)).all()
            or not groups.status.nunique().eq(1).all()
            or not groups.reason.nunique(dropna=False).eq(1).all()):
        raise ValueError("Baseline feature sets attempted different folds or support exclusions")
    pd.concat(importance, ignore_index=True).to_csv(output_dir / "feat_importance_baselines.csv", index=False)
    pd.concat(infos, ignore_index=True).drop_duplicates().to_csv(info_path, index=False)
    metrics = calculate_class_metrics(str(info_path), str(pred_path), str(output_dir / "metrics_baselines.csv")).to_pandas()
    if metrics.empty or not np.isfinite(metrics.AUROC).all():
        raise ValueError("Empty or nonfinite baseline metrics")
    completed = folds.loc[folds.status.eq("completed")]
    keys = ["Classifier_ID", "Metadata_Feature_Type", "Metadata_Control"]
    if len(completed) != len(metrics) or set(map(tuple, completed[keys].values)) != set(map(tuple, metrics[keys].values)):
        raise ValueError("Metrics do not cover every completed baseline fold")
    support = metrics.groupby(["Classifier_ID", "Metadata_Control"]).Metadata_Feature_Type.agg(set)
    if not support.map(lambda features: features == set(BASELINE_FEATURES)).all():
        raise ValueError("Baseline feature sets produced different classifier coverage")
    summary = metrics.groupby(["allele_0", "allele_1", "Metadata_Control", "Metadata_Feature_Type"]).AUROC.mean().unstack()
    summary = summary.reindex(columns=list(BASELINE_FEATURES)).add_prefix("AUROC_Mean_").reset_index()
    summary.insert(0, "Batch", batch)
    summary.to_csv(output_dir / "auroc_baselines.csv", index=False)
    (output_dir / "baseline_summary.json").write_text(json.dumps({
        "batch": batch, "plate_layout": plate_layout, "cc_threshold": cc_threshold,
        "input_cells": n_input, "eligible_cells": len(cells), "rescued_columns": rescued,
        "features": BASELINE_FEATURES, "metric_rows": len(metrics),
        "unsupported_fold_rows": int(folds.status.eq("unsupported").sum()),
        "eligibility": "Both train and test classes required; existing training imbalance bounds 0.01 to 100 retained; see fold_eligibility.csv",
        "count_definition": "Post-QC cells per imaging site, broadcast per cell; zero-cell sites absent",
        "folds": "Existing held-out plates (single_rep) or held-out wells (multi_rep)",
        "summary": "Unweighted mean of classifier AUROCs within batch/allele pair/control status; no hit calls",
        "artifacts": {p.name: digest_file(p) for p in sorted(output_dir.iterdir()) if p.is_file()},
    }, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--input_path_orig", required=True, help="Normalized unpruned profile, not raw measurements")
    parser.add_argument("--output_dir", required=True, help="New baseline run root; existing batch output is refused")
    parser.add_argument("--plate_layout", required=True, choices=["single_rep", "multi_rep"])
    parser.add_argument("--cc_threshold", type=int, default=20)
    run_baselines(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
