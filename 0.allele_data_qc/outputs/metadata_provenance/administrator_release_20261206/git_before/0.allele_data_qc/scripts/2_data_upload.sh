#!/usr/bin/env bash
set -euo pipefail

# Run through the repository environment: pixi run --locked bash this_script ...
# Login is manual; this script never configures profiles or starts SSO:
#   aws sts get-caller-identity --profile broad-imaging-administrator
# If expired:
#   aws sso login --profile broad-imaging-administrator --use-device-code --no-browser
# Open the displayed URL on your computer and enter the code.
#
# Default: read-only provenance audit. No recursive uploads and no deletions.
# Preview the reviewed files first (logs aws s3 cp --dryrun for each pending file):
#   bash 2_data_upload.sh --evidence /absolute/path/to/FRESH_AUDIT \
#       --dry-run --approve-sha256 REVIEWED_MANIFEST_SHA256
# After reviewing that preview, replace --dry-run with --apply to write to S3.
# Both modes use broad-imaging-administrator; apply requires a successful logged
# dry-run for the same manifest, profile and publisher code. Dry-run does NOT
# test write permissions. Apply keeps conditional overwrites and hash readback.
#
# General AWS CLI references only (not executed; bypass the release safeguards):
#   aws s3 cp /path/to/file.csv s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/path/to/file.csv --profile broad-imaging-administrator --dryrun
#   aws s3 sync /path/to/local/metadata/ s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/ --profile broad-imaging-administrator --dryrun
# Removing --dryrun from cp overwrites an existing object. For this release use
# the audited --apply path below, not a broad sync or ad-hoc cp.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$SCRIPT_DIR/publish_metadata.py" "$@"
