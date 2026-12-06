"""Publish only a reviewed, successful metadata audit; no recursive uploads or deletes."""
import argparse
import base64
import fcntl
import json
import os
import re
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from audit_metadata import ROOT, PM, MIRROR, BUCKET, PREFIX, audit, sha, save_json
from validate_metadata import validate

PROFILE = "broad-imaging-administrator"


def read_checked(directory, record):
    path = (directory / record["path"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Snapshot path escapes evidence directory")
    data = path.read_bytes()
    if sha(data) != record["sha256"]:
        raise ValueError(f"Snapshot hash mismatch: {path}")
    return data


def check_remote(entry, obj, data):
    digest = sha(data)
    if digest == entry["after_sha256"]:
        return "already_equal"
    if digest != entry["remote_before"]["sha256"] or obj.get("VersionId") != entry["remote_version_id"] or obj["ETag"] != entry["remote_etag"]:
        raise ValueError(f"Remote changed since audit: {entry['key']}")
    return "needs_upload"


def check_identity(response):
    arn = response["Arn"]
    if response.get("Account") != "385009899373" or not re.fullmatch(
        r"arn:aws:sts::385009899373:assumed-role/AWSReservedSSO_AdministratorAccess_[0-9a-fA-F]{16}/[^/]+", arn
    ):
        raise ValueError("CPG publication requires the verified broad-imaging-administrator SSO identity in account 385009899373")
    return arn


def publish(evidence, approved_sha, profile=PROFILE, dry_run=False):
    evidence = evidence.resolve()
    raw = (evidence / "manifest.json").read_bytes()
    if sha(raw) != approved_sha:
        raise ValueError("Explicitly approved manifest SHA256 does not match")
    manifest = json.loads(raw)
    if manifest["status"] != "audit_passed_not_published" or manifest["blockers"]:
        raise ValueError("Audit has unresolved blockers; publishing refused")
    # Old retrospective audits did not check variant/type consistency; never authorize from those alone.
    validation = validate(ROOT)
    if validation["status"] != "no_blockers_in_checked_rules":
        raise ValueError("Eight-batch final-identity validation has unresolved findings; publishing refused")
    expected = {str(Path(item["path"]).relative_to(PM)) for item in validation["files"]
                if Path(item["path"]).is_relative_to(PM)}
    targets = [entry["relative_path"] for entry in manifest["platemaps"]]
    if len(targets) != 24 or len(set(targets)) != 24 or set(targets) != expected:
        raise ValueError("Expected the exact eight-batch, 24-object audit scope; duplicates and deferred batches refused")
    # Check snapshots, ledgers, current local metadata and mirror before write credentials.
    for record in manifest["evidence_hashes"]:
        read_checked(evidence, record)
    for item in manifest["files"]:
        local = Path(item["repository_path"])
        if local.is_absolute() or ".." in local.parts:
            raise ValueError("Local metadata path escapes repository")
        current = read_checked(evidence, item["current"])
        if item.get("git_before"):
            read_checked(evidence, item["git_before"])
        if (ROOT / item["repository_path"]).read_bytes() != current:
            raise ValueError(f"Local file changed since audit: {item['repository_path']}")
    payloads = {}
    for entry in manifest["platemaps"]:
        rel = Path(entry["relative_path"])
        if rel.is_absolute() or ".." in rel.parts or entry["bucket"] != BUCKET or entry["key"] != PREFIX + rel.as_posix():
            raise ValueError("Unexpected S3 target")
        if not (len(rel.parts) == 3 and rel.parts[1] == "platemap" and rel.suffix == ".txt" or len(rel.parts) == 2 and rel.name == "barcode_platemap.csv"):
            raise ValueError("Unexpected metadata object type")
        read_checked(evidence, entry["remote_before"])
        data = (ROOT / PM / rel).read_bytes()
        if sha(data) != entry["after_sha256"] or (MIRROR / rel).read_bytes() != data:
            raise ValueError(f"Local/mirror mismatch: {rel}")
        payloads[entry["key"]] = data
    if profile != PROFILE:
        raise ValueError(f"Only the explicitly authorized {PROFILE} profile may be used")
    publisher_sha = sha(Path(__file__).read_bytes())
    session = boto3.Session(profile_name=profile)
    config = Config(connect_timeout=15, read_timeout=30, retries={"max_attempts": 2})
    identity = check_identity(session.client("sts", config=config).get_caller_identity())
    s3 = session.client("s3", config=config)
    public_s3 = session.client("s3", config=Config(signature_version=UNSIGNED, connect_timeout=15,
                                               read_timeout=30, retries={"max_attempts": 2}))
    if "IfMatch" not in s3.meta.service_model.operation_model("PutObject").input_shape.members:
        raise RuntimeError("Installed S3 client does not support conditional PutObject")
    with (evidence / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log_path = evidence / ("dry_run_receipts.jsonl" if dry_run else "publication_receipts.jsonl")
        def record(event):
            event.update(created_utc=datetime.now(timezone.utc).isoformat(), identity=identity,
                         profile=profile, manifest_sha256=approved_sha,
                         audit_git_commit=manifest.get("git_baseline"), publisher_sha256=publisher_sha,
                         mode="dry_run" if dry_run else "apply")
            with log_path.open("a") as log:
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()
                os.fsync(log.fileno())
        def fetch(entry, **kwargs):
            obj = s3.get_object(Bucket=BUCKET, Key=entry["key"], **kwargs)
            return obj, obj["Body"].read()
        # All-object preflight before the first write; per-object IfMatch closes the later race.
        pending = []
        for entry in manifest["platemaps"]:
            obj, data = fetch(entry)
            if check_remote(entry, obj, data) == "needs_upload":
                pending.append(entry)
        if dry_run:
            record({"event": "preflight_passed", "pending_objects": len(pending), "s3_writes": False})
            for entry in pending:
                command = ["aws", "s3", "cp", str(ROOT / PM / entry["relative_path"]),
                           f"s3://{BUCKET}/{entry['key']}", "--profile", profile, "--dryrun"]
                record({"event": "dry_run_command_started", "key": entry["key"], "command": command,
                        "before_sha256": entry["remote_before"]["sha256"], "after_sha256": entry["after_sha256"],
                        "before_version_id": entry["remote_version_id"]})
                result = subprocess.run(command, capture_output=True, text=True)
                record({"event": "dry_run_command_completed", "key": entry["key"],
                        "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
                print(result.stdout, end="")
                if result.returncode:
                    raise RuntimeError(f"AWS CLI dry-run failed for {entry['key']}; see {log_path}")
            # A preview never attests files that changed during its execution.
            for item in manifest["files"]:
                if sha((ROOT / item["repository_path"]).read_bytes()) != item["current"]["sha256"]:
                    raise RuntimeError(f"Local metadata/code changed during dry-run: {item['repository_path']}")
            for entry in manifest["platemaps"]:
                data = payloads[entry["key"]]
                if (ROOT / PM / entry["relative_path"]).read_bytes() != data or (MIRROR / entry["relative_path"]).read_bytes() != data:
                    raise RuntimeError(f"Local/mirror changed during dry-run: {entry['key']}")
            record({"event": "dry_run_completed", "pending_keys": [x["key"] for x in pending],
                    "s3_writes": False, "write_permissions_tested": False})
            save_json(evidence / "dry_run_status.json", {"status": "dry_run_passed_not_published",
                      "manifest_sha256": approved_sha, "profile": profile, "identity": identity,
                      "publisher_sha256": publisher_sha, "audit_git_commit": manifest.get("git_baseline"),
                      "receipts_sha256": sha(log_path.read_bytes()), "pending_keys": [x["key"] for x in pending],
                      "completed_utc": datetime.now(timezone.utc).isoformat(), "write_permissions_tested": False})
            print(f"Dry-run passed for {len(pending)} pending objects; no writes or write-permission test. Receipts: {evidence}")
            return
        # Require a completed preview of these exact inputs, including on a resumed apply.
        dry_status_path = evidence / "dry_run_status.json"
        if not dry_status_path.exists():
            raise ValueError("A successful logged --dry-run is required before --apply")
        dry_status = json.loads(dry_status_path.read_text())
        if (dry_status.get("status") != "dry_run_passed_not_published" or
                dry_status.get("manifest_sha256") != approved_sha or dry_status.get("profile") != profile or
                dry_status.get("publisher_sha256") != publisher_sha or
                dry_status.get("receipts_sha256") != sha((evidence / "dry_run_receipts.jsonl").read_bytes()) or
                not {x["key"] for x in pending} <= set(dry_status.get("pending_keys", []))):
            raise ValueError("Dry-run provenance does not match this publication; rerun --dry-run and review it")
        record({"event": "preflight_passed", "pending_objects": len(pending),
                "dry_run_status_sha256": sha(dry_status_path.read_bytes()),
                "dry_run_receipts_sha256": dry_status["receipts_sha256"]})
        for entry in pending:
            data = payloads[entry["key"]]
            record({"event": "put_started", "key": entry["key"], "before_version_id": entry["remote_version_id"],
                    "before_sha256": entry["remote_before"]["sha256"], "after_sha256": sha(data)})
            result = s3.put_object(Bucket=BUCKET, Key=entry["key"], Body=data,
                                   IfMatch=entry["remote_etag"],
                                   ChecksumSHA256=base64.b64encode(bytes.fromhex(sha(data))).decode(),
                                   **entry["remote_headers"])
            # Record the new version immediately so interrupted readback can be resumed.
            version = result.get("VersionId")
            record({"event": "put_returned", "key": entry["key"], "version_id": version,
                    "etag": result["ETag"], "after_sha256": sha(data)})
            if not version:
                raise RuntimeError("No new S3 version ID returned; stop and inspect receipts")
            _, downloaded = fetch(entry, VersionId=version)
            if sha(downloaded) != sha(data):
                raise RuntimeError(f"Uploaded version failed SHA256 readback: {entry['key']}")
            record({"event": "version_readback_verified", "key": entry["key"], "version_id": version,
                    "sha256": sha(downloaded)})
        # Do not claim synchronization until every CURRENT remote object and local copy agrees.
        verified = []
        for entry in manifest["platemaps"]:
            obj, data = fetch(entry)
            rel = Path(entry["relative_path"])
            if sha(data) != entry["after_sha256"] or (ROOT / PM / rel).read_bytes() != data or (MIRROR / rel).read_bytes() != data:
                raise RuntimeError(f"Final synchronization failed: {rel}")
            public = public_s3.get_object(Bucket=BUCKET, Key=entry["key"])["Body"].read()
            if sha(public) != entry["after_sha256"]:
                raise RuntimeError(f"Anonymous CPG readback failed: {rel}")
            verified.append({"key": entry["key"], "sha256": sha(data), "version_id": obj.get("VersionId"),
                             "anonymous_readback_verified": True})
        for item in manifest["files"]:
            if sha((ROOT / item["repository_path"]).read_bytes()) != item["current"]["sha256"]:
                raise RuntimeError(f"Local metadata/code changed during publication: {item['repository_path']}")
        record({"event": "all_objects_synchronized", "objects": verified})
        receipt_hash = sha((evidence / "publication_receipts.jsonl").read_bytes())
        save_json(evidence / "publication_status.json", {"status": "synchronized_at_readback",
                  "manifest_sha256": approved_sha, "receipts_sha256": receipt_hash,
                  "profile": profile, "identity": identity, "audit_git_commit": manifest.get("git_baseline"),
                  "publisher_sha256": publisher_sha, "dry_run_status_sha256": sha(dry_status_path.read_bytes()),
                  "verified_utc": datetime.now(timezone.utc).isoformat()})
        print(f"Verified {len(verified)} objects; uploaded {len(pending)}. Receipts: {evidence}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Perform reviewed, conditional S3 writes after a logged dry-run")
    mode.add_argument("--dry-run", "--dryrun", dest="dry_run", action="store_true",
                      help="Verify the audit and SSO identity, then log AWS CLI cp --dryrun; never write S3")
    parser.add_argument("--approve-sha256", help="SHA256 of the reviewed manifest.json")
    parser.add_argument("--profile", default=PROFILE, choices=[PROFILE])
    args = parser.parse_args()
    if args.apply or args.dry_run:
        if not args.evidence or not args.approve_sha256:
            parser.error("--dry-run/--apply requires --evidence and --approve-sha256")
        publish(args.evidence, args.approve_sha256, args.profile, dry_run=args.dry_run)
    elif args.evidence:
        print((args.evidence / "status.json").read_text())
        print("Read-only: review manifest.json and changes/; --apply is required for S3 writes.")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        audit(ROOT / "0.allele_data_qc/outputs/metadata_provenance" / stamp)
