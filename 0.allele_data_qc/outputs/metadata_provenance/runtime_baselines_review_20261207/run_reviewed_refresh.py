"""One-shot reviewed classification recipe; source, inputs and wait-PIDs are pinned in the plan.

Run inside the locked Pixi environment. Two 64-core-affinity workers; no preprocessing,
no uploads, no overwrites, and no promotion of newly selected feature sets.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import psutil


def run(plan_path, approved_sha):
    raw = Path(plan_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != approved_sha:
        raise ValueError("Run-plan hash does not match approval")
    plan = json.loads(raw)
    pipeline = Path(plan["source_worktree"]) / "2.snakemake_pipeline"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pipeline, text=True).strip()
    if commit != plan["source_commit"]:
        raise ValueError("Wrong source checkout")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 128:
        raise ValueError("This reviewed two-worker recipe requires 128 available logical CPUs")
    jobs = plan["jobs"]
    numbers = [job["number"] for job in jobs]
    if sorted(numbers) != [7, 8, 11, 12, 13, 14, 15, 16, 18, 19]:
        raise ValueError("Unexpected or duplicate batch scope")
    for job in jobs:
        expected = "multi_rep" if job["number"] in [11, 12] else "single_rep"
        if job["plate_layout"] != expected:
            raise ValueError("Incorrect replicate layout")
        configs = list((pipeline / "inputs/configs").glob(f"*_Batch_{job['number']}.json"))
        if len(configs) != 1:
            raise ValueError("Ambiguous batch configuration")
        config = json.loads(configs[0].read_text())
        if (job["batch"], job["plate_layout"], job["cc_threshold"]) != (
            config["Metadata_Batch"], config["plate_layout"], config["cc_threshold"]
        ):
            raise ValueError("Run plan disagrees with committed batch configuration")
        if len(job["inputs"]) != 2 or any(Path(r["path"]).parent.name != job["batch"] for r in job["inputs"]):
            raise ValueError("Run plan uses profiles from a different batch")
    recipe = Path(__file__).resolve()
    evidence_root = recipe.parents[4]
    evidence_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=evidence_root, text=True).strip()
    for path in [recipe, Path(plan_path).resolve()]:
        committed = subprocess.check_output(["git", "show", f"{evidence_commit}:{path.relative_to(evidence_root)}"], cwd=evidence_root)
        if committed != path.read_bytes():
            raise ValueError("Uncommitted recipe or run plan")
    sys.path.insert(0, str(pipeline))
    from launch_provenance import verify
    output = Path(plan["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with (output / "queue_receipts.jsonl").open("x") as receipts:
        def record(event, **details):
            with lock:
                receipts.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}) + "\n")
                receipts.flush()
                os.fsync(receipts.fileno())
        record("queued", source_commit=commit, evidence_commit=evidence_commit,
               recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(), plan_sha256=approved_sha, jobs=numbers)
        def still_running(identity):
            try:
                proc = psutil.Process(identity["pid"])
                return proc.create_time() == identity["create_time"] and proc.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False
        while any(still_running(identity) for identity in plan["wait_for_processes"]):
            time.sleep(30)
        record("prior_workers_exited")
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2", "POLARS_MAX_THREADS": "8",
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        def worker(slot):
            affinity = ",".join(map(str, cpus[64 * slot:64 * (slot + 1)]))
            for phase, script, summary in [
                ("baselines", "classify_baselines.py", "baseline_summary.json"),
                ("classification", "rerun_classification.py", "classification_summary.json"),
            ]:
                for job in jobs[slot::2]:
                    record("resources_checked", batch=job["batch"], phase=phase,
                           cpu_utilization_pct=psutil.cpu_percent(interval=1),
                           memory_available_bytes=psutil.virtual_memory().available)
                    verify(job["inputs"])
                    command = ["taskset", "-c", affinity, sys.executable, "launch_provenance.py",
                               "--batch", str(job["number"]), "--", sys.executable,
                               f"classification/{script}", "--input_path", job["inputs"][0]["path"],
                               "--input_path_orig", job["inputs"][1]["path"],
                               "--output_dir", str(output / phase), "--plate_layout", job["plate_layout"],
                               "--cc_threshold", str(job["cc_threshold"])]
                    record("job_started", batch=job["batch"], phase=phase, affinity=affinity, command=command)
                    with (output / f"B{job['number']}_{phase}.log").open("x") as log:
                        result = subprocess.run(command, cwd=pipeline, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        record("job_failed", batch=job["batch"], phase=phase, exit_code=result.returncode)
                        raise RuntimeError(f"{job['batch']} {phase} failed; inspect the preserved log")
                    artifact = output / phase / job["batch"] / summary
                    if not artifact.is_file():
                        raise RuntimeError(f"Missing success summary: {artifact}")
                    record("job_completed", batch=job["batch"], phase=phase, summary=str(artifact),
                           summary_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, slot) for slot in [0, 1]]
            for future in futures:
                future.result()
        record("all_commands_completed", requires_output_coverage_review=True,
               historical_profile_lineage_fully_attested=False, s3_writes=False)


if __name__ == "__main__":
    run(*sys.argv[1:])
