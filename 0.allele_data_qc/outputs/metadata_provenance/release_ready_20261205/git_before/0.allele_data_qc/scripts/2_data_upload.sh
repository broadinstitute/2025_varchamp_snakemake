#!/usr/bin/env bash
set -euo pipefail

# Default: read-only provenance audit. No recursive uploads and no deletions.
# After review and CPG authentication:
#   bash 2_data_upload.sh --evidence /absolute/path/to/audit \
#       --apply --approve-sha256 REVIEWED_MANIFEST_SHA256 \
#       --profile varchamp-cpg-publisher
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$SCRIPT_DIR/publish_metadata.py" "$@"
