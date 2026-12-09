"""Record input SHA256s BEFORE execution and check them again afterward.

Both repository launchers use this gate. Existing results are never relabeled as
newly attested outputs: the manifest explicitly records possible legacy cache reuse.
No AWS credentials or environment-variable dump is stored.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PIPELINE = Path(__file__).resolve().parent


def digest_file(path):
    """Stream large SQLite/Parquet inputs; refuse files changing during hashing."""
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
    ):
        raise RuntimeError(f"Input changed while hashing: {path}")
    return {"sha256": digest.hexdigest(), "bytes": after.st_size,
            "resolved_path": str(path.resolve())}


def save(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    with path.with_suffix(path.suffix + ".sha256").open("x") as checksum:
        checksum.write(hashlib.sha256(data).hexdigest() + "  " + path.name + "\n")
        checksum.flush()
        os.fsync(checksum.fileno())


def select_sqlite(backend, valid):
    return sorted(p / f"{p.name}.sqlite" for p in backend.iterdir()
                  if p.name in valid and "widefield" not in p.name)


def run(batch, command):
    if not command:
        raise ValueError("A command is required after --")
    configs = list((PIPELINE / "inputs/configs").glob(
        f"*_Batch_{batch}.json" if batch.isdigit() else f"{batch}.json"))
    if len(configs) != 1:
        raise ValueError(f"Expected exactly one configuration for {batch}")
    config_path = configs[0]
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    batch_name = config["Metadata_Batch"]
    inputs = PIPELINE / config["input_dir"]
    metadata = inputs / "metadata/platemaps" / batch_name
    files = {config_path, PIPELINE / "launch_provenance.py"}
    files.update(p for p in metadata.rglob("*") if p.is_file())
    files.update(PIPELINE.glob("*.py"))
    files.update(PIPELINE.glob("*.sh"))
    files.update((PIPELINE / "inputs/snakemake_files").glob("Snakefile*"))
    for directory in ["classification", "preprocess", "profiling", "rules"]:
        files.update(p for p in (PIPELINE / directory).rglob("*") if p.suffix in {".py", ".smk", ".sh"})
    files.update([PIPELINE.parent / "pyproject.toml", PIPELINE.parent / "pixi.lock"])
    large_inputs = set()
    backend = None
    barcode_bytes = None
    if command[0] == "snakemake":
        barcode_bytes = (metadata / "barcode_platemap.csv").read_bytes()
        valid = {r["Assay_Plate_Barcode"] for r in csv.DictReader(io.StringIO(barcode_bytes.decode()))}
        backend = inputs / "single_cell_profiles" / batch_name
        selected = select_sqlite(backend, valid)
        if not selected:
            raise ValueError(f"No selected SQLite plates for {batch_name}")
        large_inputs.update(selected)
    # GFP-control classification consumes the two existing profile files supplied on its CLI.
    for i, arg in enumerate(command[:-1]):
        if arg in {"--input_path", "--input_path_orig"}:
            large_inputs.add(PIPELINE / command[i + 1])
    if not large_inputs:
        raise ValueError("No data inputs selected; unsupported launch command")
    evidence_root = PIPELINE / "outputs/launch_provenance" / batch_name
    evidence_root.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-"), dir=evidence_root))
    outputs = PIPELINE / config["output_dir"]
    existing = [str(p.relative_to(PIPELINE)) if p.is_relative_to(PIPELINE) else str(p)
                for folder in [outputs / "batch_profiles" / batch_name,
                               outputs / "single_cell_profiles" / batch_name,
                               outputs / "classification_results" / batch_name]
                if folder.exists() for p in folder.rglob("*") if p.is_file()]
    started = datetime.now(timezone.utc).isoformat()
    records = []
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PIPELINE, capture_output=True, text=True, check=True)
        source_commit = git.stdout.strip()
        for path in sorted(files | large_inputs):
            identity = digest_file(path)
            record = {"path": str(path.absolute()), "kind": "data" if path in large_inputs else "metadata_or_code", **identity}
            if path not in large_inputs:
                relative = path.relative_to(PIPELINE.parent)
                snapshot = evidence / "snapshots" / relative
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                source_bytes = path.read_bytes()
                committed = subprocess.run(
                    ["git", "show", f"{source_commit}:{relative.as_posix()}"],
                    cwd=PIPELINE, capture_output=True,
                )
                if committed.returncode or committed.stdout != source_bytes:
                    raise RuntimeError(f"Uncommitted execution input; commit before launching: {path}")
                snapshot.write_bytes(source_bytes)
                if digest_file(snapshot)["sha256"] != identity["sha256"]:
                    raise RuntimeError(f"Input changed during snapshot: {path}")
                record["snapshot"] = str(snapshot.relative_to(evidence))
            records.append(record)
        if config_path.read_bytes() != config_bytes or (barcode_bytes is not None and
                (metadata / "barcode_platemap.csv").read_bytes() != barcode_bytes):
            raise RuntimeError("Configuration or barcode selection changed during input recording")
        if backend is not None and select_sqlite(backend, valid) != selected:
            raise RuntimeError("SQLite plate inventory changed before launch")
        launch = {"schema_version": 2, "recording_started_utc": started,
                  "launch_ready_utc": datetime.now(timezone.utc).isoformat(),
                  "batch": batch_name, "command": command, "cwd": str(PIPELINE),
                  "git_commit": source_commit, "execution_inputs_match_commit": True,
                  "python": sys.version, "files": records,
                  "preexisting_outputs": existing,
                  "legacy_output_lineage_verified": False,
                  "scope": "Pre-launch input-byte record and post-execution equality check; not a hermetic execution or proof of legacy output lineage."}
        save(evidence / "launch.json", launch)
        print(f"Pre-launch provenance recorded: {evidence / 'launch.json'}", flush=True)
        # Recheck small mutable code/metadata immediately before spawning; data is rehashed after execution.
        verify([r for r in records if r["kind"] != "data"])
        result = subprocess.run(command, cwd=PIPELINE)
        changed = verify(records, fail=False)
        if backend is not None and select_sqlite(backend, valid) != selected:
            changed.append(str(backend) + " (plate inventory changed)")
        save(evidence / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
             "command_exit_code": result.returncode, "changed_inputs": changed,
             "status": "failed_input_integrity" if changed else ("command_failed" if result.returncode else "completed_input_hash_checks"),
             "legacy_cache_reuse_possible": bool(existing)})
        if changed:
            raise RuntimeError(f"Input integrity failed; do not accept this run: {evidence}")
        return result.returncode
    except Exception as exc:
        save(evidence / "failure.json", {"failed_utc": datetime.now(timezone.utc).isoformat(),
             "error_type": type(exc).__name__, "error": str(exc)})
        raise


def verify(records, fail=True):
    changed = []
    for record in records:
        try:
            current = digest_file(record["path"])
            if current != {k: record[k] for k in ["sha256", "bytes", "resolved_path"]}:
                changed.append(record["path"])
        except (OSError, RuntimeError):
            changed.append(record["path"])
    if changed and fail:
        raise RuntimeError(f"Inputs changed before launch: {changed}")
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    sys.exit(run(args.batch, command))
