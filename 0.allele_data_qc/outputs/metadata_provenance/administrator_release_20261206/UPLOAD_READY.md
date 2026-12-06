# VarChAMP upload handoff — administrator SSO

**State: awaiting owner login, then a live authenticated dry-run. No upload has occurred.**

## What is ready

- Uploader commit: `192372c96c2911e2305c4741a8726d3a39d28629`.
- Profile: **`broad-imaging-administrator` only**. No AWS configuration or deprecated profiles were inspected or modified during this migration.
- Fresh audit: [manifest.json](manifest.json), status `audit_passed_not_published`, zero blockers.
- Fresh manifest SHA256: **`d487156cf14d4e9fc47e1072c1fb76fd8cb304fb89f38fbbd31b39eccfaee2b6`**.
- All **24 targets, before/after hashes, remote versions/ETags and content headers match the reviewed release**. There are still **17 pending objects**: 16 platemaps and the row-order-only B7 barcode map. No metadata bytes were changed by this authentication update.
- B18/19 remain excluded. No recursive upload, deletion, raw-data change or downstream rerun is involved.
- **20 offline tests passed.** Their AWS/CLI calls used temporary mocked fixtures, not live uploads. Local checks also verified that the new audit reaches the authentication boundary and that the old audit cannot authorize the changed uploader. Authentication was deliberately intercepted in those checks.

The [release-link record](release_link.json) binds this manifest and uploader commit to the approved [line-by-line metadata review](../release_review_20261206/REVIEW.md), its commit `2fb7e41`, and the prior manifest SHA256 `f4fe6af87041cf2cc322ef11bf0dc956eaa90eaf4941f5bc9739341fefa7d344`. **The old review's data diffs remain valid; its old authentication/upload commands are superseded.** Use the commands below and the current [upload guide](../../../scripts/UPLOAD_METADATA.md).

## 1. Owner runs login separately

Use `aws` directly if already available, or prefix it with `pixi run --locked` from the repository root:

```bash
aws sts get-caller-identity --profile broad-imaging-administrator
```

If expired:

```bash
aws sso login \
  --profile broad-imaging-administrator \
  --use-device-code --no-browser
```

Open the displayed URL and enter the code. Repeat the identity check. The expected account is `385009899373` with an AdministratorAccess SSO assumed-role identity. Then tell the agent login is ready. Do not paste credentials or tokens into chat.

## 2. Logged dry-run — next agent action after login

From the repository root:

```bash
pixi run --locked bash 0.allele_data_qc/scripts/2_data_upload.sh \
  --evidence 0.allele_data_qc/outputs/metadata_provenance/administrator_release_20261206 \
  --approve-sha256 d487156cf14d4e9fc47e1072c1fb76fd8cb304fb89f38fbbd31b39eccfaee2b6 \
  --profile broad-imaging-administrator \
  --dry-run
```

This verifies the manifest, local/mirror bytes, current S3 versions and caller identity, then executes `aws s3 cp ... --profile broad-imaging-administrator --dryrun` for each pending object. It does not write to S3 or test write permissions.

Review and preserve the new `dry_run_receipts.jsonl` and `dry_run_status.json`. They will record exact destinations, arguments, exit codes, stdout/stderr, old/new hashes, identity, audit commit and publisher-code hash. **These files do not yet exist; the authenticated dry-run has not happened.** Commit the real receipts after reviewing them; do not substitute the offline test output for a live preview.

## 3. Apply — only after dry-run review and approval

**This command writes to S3. Do not run it as part of the login or dry-run steps.**

```bash
pixi run --locked bash 0.allele_data_qc/scripts/2_data_upload.sh \
  --evidence 0.allele_data_qc/outputs/metadata_provenance/administrator_release_20261206 \
  --approve-sha256 d487156cf14d4e9fc47e1072c1fb76fd8cb304fb89f38fbbd31b39eccfaee2b6 \
  --profile broad-imaging-administrator \
  --apply
```

Apply refuses to proceed without a successful, untampered dry-run bound to this manifest, profile and publisher code. It rechecks all objects and uses conditional S3 writes rather than unconditional `cp`/`sync`; new VersionIds and SHA256 readbacks are logged. Final success requires all 24 remote/local/mirror objects to match and anonymous S3 readback to pass.

## 4. Record the actual outcome

After the real apply, preserve and commit `publication_receipts.jsonl` and `publication_status.json`, together with the dry-run receipts. The apply log links the dry-run hashes, manifest hash, audit commit, publisher hash and authenticated identity. The publication status hashes the complete log and records final verification time. Do not claim synchronization before it says `synchronized_at_readback`; keep partial/failed logs if a run stops.

The sealed audit and previous reviews remain unchanged. Later receipt commits extend the evidence chain; no Git push occurs automatically. If any metadata, code, mirror bytes or remote version changes, stop and prepare a fresh audit rather than changing this manifest or reusing its approval hash.
