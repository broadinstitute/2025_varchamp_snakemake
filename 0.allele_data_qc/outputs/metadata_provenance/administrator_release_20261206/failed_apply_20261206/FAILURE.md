# CPG publication attempt — blocked, not published

## Outcome

The owner explicitly approved the final upload and re-download verification. The guarded publisher was invoked with `--apply`, the approved manifest hash, and **only `broad-imaging-administrator`**.

On 2026-12-06, preflight succeeded at **21:24:48 UTC**, but the first `PutObject` returned:

```text
botocore.errorfactory.AccessDenied: An error occurred (AccessDenied) when calling the PutObject operation: Access Denied
```

First attempted object:

```text
s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/platemaps/2024_01_23_Batch_7/barcode_platemap.csv
```

The publisher stopped immediately. Its [receipt snapshot at failure](publication_receipts_at_failure.jsonl) contains only `preflight_passed` and `put_started`; the [live append-only log](../publication_receipts.jsonl) is preserved for future resumption; there is no `put_returned`, version readback, synchronization event, or successful publication status. The exception above was captured in the agent execution output, not by the publisher's JSONL logger. No AWS request ID was captured; no write was repeated to obtain one.

**This is a failed publication attempt, not a successful CPG metadata release.** A successful dry-run did not establish write permission.

## Independent re-download result

[verify_remote.py](verify_remote.py) made only STS identity and S3 GET requests. It fetched all 24 current objects using the authorized profile and independently fetched the same objects anonymously. The authenticated bytes were saved under [readback/downloaded/](readback/downloaded/).

The [per-file verification record](readback/verification.json), completed at **2026-12-06T21:26:18.019532+00:00**, confirms:

- **24/24** downloaded objects exactly match their **pre-upload bytes, SHA256s, VersionIds, ETags and audited content headers**.
- **24/24** anonymous downloads match authenticated bytes and VersionIds.
- **24/24** proposed local files exactly match the approved snapshots, mirror and Git blobs at the attempt's HEAD.
- **7/24** remote objects already match the approved payloads; **17 remain pending**, exactly as before the attempt.
- No new current object version was observed. No successful upload is recorded.

The verification checks current object state at readback; it is not an audit of every historical/noncurrent S3 version. B18/19 and out-of-scope objects were not touched or audited.

## Git-to-CPG provenance mapping

| Stage | Commit or artifact |
|---|---|
| Latest commit changing active metadata | `c2ac6b03e2360219b11cbf53e7d14e678cac6a0a` — finalized labels and removed stale construct fields |
| Cleanup decision and recoverable history | `ac8cb7b407a869051e2a80b3e448d33b0efaeec3` |
| Complete metadata diff review | `2fb7e41` |
| Administrator uploader and dry-run gate | `192372c96c2911e2305c4741a8726d3a39d28629` |
| Fresh audit and release link | `41f3303` |
| Reviewed authenticated dry-run / HEAD at apply | `9ff7635fbcaf80aefa5fe840b7a65343a1454409` |
| Exact approved manifest | `d487156cf14d4e9fc47e1072c1fb76fd8cb304fb89f38fbbd31b39eccfaee2b6` |
| Failed-attempt receipts SHA256 | `ffbe32fa7e70f363360b2af47a0a350c06a2bdc166f7f915df018f858d3932ab` |

Each of the 24 objects in `readback/verification.json` records its repository path, **last metadata-changing commit**, approved and observed hashes, S3 version/ETag, and saved download path. Sixteen platemaps last changed in `c2ac6b0`; the barcode maps have older per-file commits. The B7 barcode reorder is a pending byte-order change relative to S3, not a new change made by this upload attempt.

These records map **proposed Git metadata to an attempted publication**, and preserved S3 state to its observed versions. They must not be cited as proof that commit `c2ac6b0` was successfully deployed to CPG. The commit containing this failure record and the receipts closes this attempt's repository provenance; determine it with `git log -1 --format=%H -- 0.allele_data_qc/outputs/metadata_provenance/administrator_release_20261206/failed_apply_20261206/FAILURE.md` rather than placing a self-referential commit hash inside the file.

## Next action

The owner or bucket administrator must investigate effective write permissions for the existing `broad-imaging-administrator` identity on the exact metadata prefix. The generic `AccessDenied` response does **not** identify which policy denied the operation. No policy, credential, deprecated profile, encryption setting, or alternate identity was inspected or changed to bypass it.

After permission is confirmed, run another logged dry-run and review it before resuming the guarded apply. Preserve these failed-attempt receipts and snapshots. The publisher will recheck remote versions and approved bytes; any drift requires a fresh audit. Do not use an unguarded copy/sync or claim success based only on login/read access.

No Git push, downstream notebook execution, source-data modification, or unrelated working-tree cleanup was performed.
