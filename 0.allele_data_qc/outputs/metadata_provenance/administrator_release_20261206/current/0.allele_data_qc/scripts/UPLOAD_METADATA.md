# VarChAMP metadata upload — administrator SSO workflow

This guide supersedes authentication/upload commands in historical release reviews. Their data diffs and checksums remain valid historical evidence; do not rewrite them.

**Only `broad-imaging-administrator` is used.** Do not inspect, configure, remove, or try deprecated profiles. Login is manual. The scripts never start SSO or modify AWS configuration.

## 1. Owner: verify login

From the repository root, use `pixi run --locked aws` in place of `aws` if the CLI is not on your PATH:

```bash
aws sts get-caller-identity --profile broad-imaging-administrator
```

If expired:

```bash
aws sso login \
  --profile broad-imaging-administrator \
  --use-device-code --no-browser
```

Open the displayed URL on your computer and enter the code. Repeat the identity check. The uploader requires account `385009899373` and an `AWSReservedSSO_AdministratorAccess_<16-hex-character-suffix>` assumed-role identity. An identity mismatch stops the workflow; do not bypass it.

## 2. Bind the reviewed data to the committed uploader

The release covers exactly 24 objects (16 platemaps and eight barcode maps) for B7/8/11/12/13/14/15/16. B18/19 and all other batches are excluded. The reviewed proposal changes 17 objects; seven are already identical. No deletions or recursive directory uploads are performed.

When uploader code changes, the previous audit cannot authorize it: that audit snapshots the previous code. Commit the uploader changes, then generate a **new** read-only audit:

```bash
pixi run --locked python 0.allele_data_qc/scripts/audit_metadata.py \
  --output 0.allele_data_qc/outputs/metadata_provenance/NEW_UNIQUE_RELEASE_DIRECTORY
```

Require `audit_passed_not_published` and no blockers. Compare all object targets and proposed SHA256s with the reviewed release; any metadata change needs a new data review. Record the old/new manifest hashes, audit-producing commit, uploader hashes and comparison in a release-link record. Preserve the old review and before/after snapshots.

The pending operation is still an overwrite of existing S3 metadata. The audit retains old bytes, VersionIds, ETags and proposed hashes for every object. Do not edit files after auditing; the publisher refuses local/mirror or remote drift.

## 3. Agent or owner: dry-run first

After the owner confirms login, run from the repository root. Fill in the fresh evidence directory and **reviewed** manifest hash from the release-link record:

```bash
EVIDENCE=0.allele_data_qc/outputs/metadata_provenance/FRESH_RELEASE_DIRECTORY
MANIFEST_SHA=REVIEWED_MANIFEST_SHA256

pixi run --locked bash 0.allele_data_qc/scripts/2_data_upload.sh \
  --evidence "$EVIDENCE" \
  --approve-sha256 "$MANIFEST_SHA" \
  --dry-run
```

The default profile is `broad-imaging-administrator`; other profiles are refused. `--dryrun` is an alias for `--dry-run`.

The script checks the manifest, every local snapshot, current metadata, mirror, caller identity and all live remote objects. For each pending object it executes and logs:

```bash
aws s3 cp ACTUAL_LOCAL_FILE ACTUAL_S3_URI \
  --profile broad-imaging-administrator --dryrun
```

It records exact arguments, exit code, stdout/stderr, before/after hashes, old VersionIds, caller ARN, audit Git commit and publisher-code hash. **Dry-run makes no S3 writes and does not test write permissions.** It is not an automatic authorization to apply.

Inspect:

- `dry_run_receipts.jsonl`: append-only preview log.
- `dry_run_status.json`: successful completion, pending keys, manifest/profile/publisher binding and receipt SHA256.

A failed preview cannot authorize an upload. A failed later CLI preview invalidates the earlier successful status until another successful preview is run and reviewed.

## 4. Apply only after the dry-run is reviewed

**This command writes to S3:**

```bash
pixi run --locked bash 0.allele_data_qc/scripts/2_data_upload.sh \
  --evidence "$EVIDENCE" \
  --approve-sha256 "$MANIFEST_SHA" \
  --apply
```

The script requires a successful logged dry-run for the same manifest, profile and publisher code. It rechecks all live objects before writing. Actual writes retain the audited publisher's conditional `PutObject`/`IfMatch` safeguards instead of using unconditional `aws s3 cp` or broad `sync`. This prevents overwriting an object changed after the audit and preserves the audited content headers. It never falls back to another identity.

Each write records intent, old hash/version, returned new VersionId/ETag and SHA256 readback. Final success requires all 24 current objects to match the local and mirror copies and to pass anonymous readback. A partial run is not success. Re-running the same approved apply safely skips already-matching bytes and completes pending objects, provided the original dry-run binding and all other checks still hold.

## 5. Close the provenance chain

After a real dry-run/apply, preserve and commit the newly produced evidence, including:

- Fresh `manifest.json`, `manifest.sha256`, snapshots and release-link record.
- `dry_run_receipts.jsonl` and `dry_run_status.json`.
- `publication_receipts.jsonl` and `publication_status.json` after apply.

Every apply event records the manifest hash, audit Git commit, publisher hash, profile and identity. The apply preflight links the dry-run status/log hashes. Publication status hashes the entire publication log and records final verification time. Preserve failed/partial logs too; do not delete, truncate or rewrite them to make a run look successful. Status files summarize completed runs; consult timestamps and append-only logs for failed or later attempts.

Do not claim upload success until `publication_status.json` says `synchronized_at_readback`. Do not claim these receipts exist before a real attempt. No Git push or rollback happens automatically. Rollback requires separate approval and fresh remote-version checks; old bytes/VersionIds are recovery evidence, not permission to overwrite a later writer.

## General AWS CLI reference — not the audited release path

For a separately approved single-file operation, `aws s3 cp` replaces an existing destination. Adding `--dryrun` only previews the action; it does not test write permissions:

```bash
aws s3 cp /path/to/local/file.csv \
  s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/path/to/file.csv \
  --profile broad-imaging-administrator --dryrun
```

A directory preview is:

```bash
aws s3 sync /path/to/local/metadata/ \
  s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/ \
  --profile broad-imaging-administrator --dryrun
```

These are reference commands, not substitutes for this release's exact target list, audited dry-run and conditional apply. Do not remove `--dryrun` from them to bypass the provenance gate.
