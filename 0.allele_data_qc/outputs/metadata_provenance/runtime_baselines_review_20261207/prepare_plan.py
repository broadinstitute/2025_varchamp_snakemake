"""Read-only profile preflight and hash-pinned plan for the reviewed classification refresh."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import psutil

EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[3]
PIPELINE = ROOT / "2.snakemake_pipeline"
RUNROOT = PIPELINE / "outputs/reviewed_classification_20261207"
SOURCE = RUNROOT / "source"
sys.path.insert(0, str(SOURCE / "2.snakemake_pipeline"))
from launch_provenance import digest_file
from classification.classify_baselines import load_baselines


def main():
    destination = EVIDENCE / "run_plan.json"
    if destination.exists():
        raise FileExistsError(destination)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    if not commit.startswith("9634f13"):
        raise ValueError("Unexpected reviewed source commit")
    waiting = {}
    for pid in [2016959, 2016960]:
        try:
            parent = psutil.Process(pid)
            if "run_refresh_batch.sh" not in " ".join(parent.cmdline()):
                raise ValueError("Prior worker PID now refers to an unrelated process")
            for proc in [parent, *parent.children(recursive=True)]:
                try:
                    waiting[proc.pid] = {"pid": proc.pid, "create_time": proc.create_time()}
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
    plan = {
        "source_commit": commit, "source_worktree": str(SOURCE), "output_root": str(RUNROOT / "run"),
        "wait_for_processes": list(waiting.values()), "jobs": [],
        "policy": "Baseline and standard/GFP/GFP-control classification only; no preprocessing or notebook execution",
        "resources": {"workers": 2, "cpu_affinity_each": 64, "visible_gpus": [0, 1, 2]},
        "input_lineage": "Existing selected profiles are retained and hash-pinned; historical preprocessing helper bytes are not fully attested. B13/B14 use verified corrected unpruned profiles only.",
        "review_reports": {name: digest_file(EVIDENCE / name)["sha256"] for name in [
            "baseline_review_passed.txt", "classification_wrapper_review_passed.txt"]},
    }
    for number in [7, 8, 11, 12, 13, 14, 15, 16, 18, 19]:
        configs = list((SOURCE / "2.snakemake_pipeline/inputs/configs").glob(f"*_Batch_{number}.json"))
        if len(configs) != 1:
            raise ValueError("Ambiguous batch")
        config = json.loads(configs[0].read_text())
        batch = config["Metadata_Batch"]
        final = PIPELINE / "outputs/batch_profiles" / batch / (config["pipeline"] + ".parquet")
        full_root = PIPELINE / "outputs/batch_profiles"
        if number in [13, 14]:
            full_root = PIPELINE / "outputs/wt_role_refresh_20261206/workspace/2.snakemake_pipeline/outputs/batch_profiles"
        full = full_root / batch / "profiles_tcdropped_filtered_var_mad_outlier.parquet"
        paths = [final, full]
        before = [(p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths]
        cells, rescued = load_baselines(final, full)
        bad = cells.Metadata_symbol.eq(cells.Metadata_gene_allele) & cells.Metadata_node_type.eq("allele")
        if bad.any():
            raise ValueError(f"Uncorrected WT roles in final profile: {batch}")
        records = [{"path": str(p), **digest_file(p)} for p in paths]
        if before != [(p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths]:
            raise ValueError("Profile changed during preflight")
        plan["jobs"].append({"number": number, "batch": batch, "plate_layout": config["plate_layout"],
                             "cc_threshold": config["cc_threshold"], "inputs": records,
                             "preflight_cells": len(cells), "rescued_columns": rescued})
        print(batch, "preflight passed", len(cells), "cells", flush=True)
    data = (json.dumps(plan, indent=2) + "\n").encode()
    with destination.open("xb") as handle:
        handle.write(data)
    (EVIDENCE / "run_plan.sha256").write_text(hashlib.sha256(data).hexdigest() + "  run_plan.json\n")


if __name__ == "__main__":
    main()
