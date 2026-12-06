"""Read-only post-failure readback. Run from repository root; pass a NEW output directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import boto3
from botocore import UNSIGNED
from botocore.config import Config

sys.path.insert(0, str(Path.cwd() / "0.allele_data_qc/scripts"))
from audit_metadata import ROOT, PM, MIRROR, BUCKET, sha, save_json
from publish_metadata import PROFILE, check_identity, read_checked

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
evidence = Path(__file__).resolve().parent.parent
manifest_bytes = (evidence / "manifest.json").read_bytes()
assert sha(manifest_bytes) == "d487156cf14d4e9fc47e1072c1fb76fd8cb304fb89f38fbbd31b39eccfaee2b6"
manifest = json.loads(manifest_bytes)
assert len(manifest["platemaps"]) == len({x["key"] for x in manifest["platemaps"]}) == 24
for record in manifest["evidence_hashes"]:
    read_checked(evidence, record)
files = {x["repository_path"]: x for x in manifest["files"]}
args.output.mkdir(parents=True, exist_ok=False)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
config = Config(connect_timeout=15, read_timeout=30, retries={"max_attempts": 2})
session = boto3.Session(profile_name=PROFILE)
identity = check_identity(session.client("sts", config=config).get_caller_identity())
s3 = session.client("s3", config=config)
public = session.client("s3", config=Config(signature_version=UNSIGNED, connect_timeout=15, read_timeout=30))
objects = []
for entry in manifest["platemaps"]:
    rel = Path(entry["relative_path"])
    assert not rel.is_absolute() and ".." not in rel.parts
    local_path = PM / rel
    local = (ROOT / local_path).read_bytes()
    approved = read_checked(evidence, files[str(local_path)]["current"])
    assert sha(local) == entry["after_sha256"] and local == approved == (MIRROR / rel).read_bytes()
    assert subprocess.check_output(["git", "show", f"{head}:{local_path}"], cwd=ROOT) == approved
    last_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", head, "--", str(local_path)], cwd=ROOT, text=True).strip()
    response = s3.get_object(Bucket=BUCKET, Key=entry["key"])
    data = response["Body"].read()
    anonymous = public.get_object(Bucket=BUCKET, Key=entry["key"])
    public_data = anonymous["Body"].read()
    destination = args.output / "downloaded" / rel
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(data)
    objects.append({"key": entry["key"], "repository_path": str(local_path),
        "last_metadata_change_commit": last_commit, "sha256": sha(data), "bytes": len(data),
        "downloaded_path": str(destination.relative_to(args.output)),
        "version_id": response.get("VersionId"), "etag": response["ETag"],
        "before_sha256": entry["remote_before"]["sha256"], "approved_sha256": entry["after_sha256"],
        "unchanged_from_before": data == read_checked(evidence, entry["remote_before"]),
        "unchanged_version_and_etag": response.get("VersionId") == entry["remote_version_id"] and response["ETag"] == entry["remote_etag"],
        "headers_match_audit": all(response.get(k) == v for k, v in entry["remote_headers"].items()),
        "matches_approved_bytes": data == approved,
        "anonymous_sha256": sha(public_data), "anonymous_bytes_match": public_data == data,
        "anonymous_version_matches": anonymous.get("VersionId") == response.get("VersionId"),
        "observed_utc": datetime.now(timezone.utc).isoformat()})
unchanged = all(x["unchanged_from_before"] and x["unchanged_version_and_etag"] and x["headers_match_audit"] and x["anonymous_bytes_match"] and x["anonymous_version_matches"] for x in objects)
report = {"status": "all_24_unchanged_after_failed_apply" if unchanged else "unexpected_remote_drift",
    "created_utc": datetime.now(timezone.utc).isoformat(), "profile": PROFILE, "identity": identity,
    "verification_git_head": head, "manifest_sha256": sha(manifest_bytes),
    "publisher_receipts_sha256": sha((evidence / "publication_receipts.jsonl").read_bytes()),
    "verifier_sha256": sha(Path(__file__).read_bytes()), "s3_writes_by_this_verifier": False,
    "matches_approved_count": sum(x["matches_approved_bytes"] for x in objects),
    "pending_count": sum(not x["matches_approved_bytes"] for x in objects), "objects": objects}
save_json(args.output / "verification.json", report)
assert unchanged, "Remote differs from pre-upload audit; inspect verification.json and stop"
assert report["matches_approved_count"] == 7 and report["pending_count"] == 17
print(json.dumps({k: v for k, v in report.items() if k not in ("objects", "identity")}, indent=2))
