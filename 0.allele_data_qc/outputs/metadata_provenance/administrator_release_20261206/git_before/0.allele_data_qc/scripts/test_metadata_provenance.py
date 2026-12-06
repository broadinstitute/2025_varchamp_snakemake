"""Small offline safety checks; no AWS credentials, network calls or repository writes."""
import io
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audit_metadata import cell_changes, sha, tsv, save_json, repair_combined_tsv
from publish_metadata import PROFILE, check_identity, check_remote, publish, read_checked


class MetadataProvenanceTests(unittest.TestCase):
    def test_cli_preview_and_apply_are_mutually_exclusive_and_profile_is_fixed(self):
        script = Path(__file__).with_name("publish_metadata.py")
        for arguments in [["--apply", "--dry-run"], ["--dryrun"], ["--profile", "unapproved-profile"]]:
            result = subprocess.run([sys.executable, str(script), *arguments], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
        help_result = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0)
        self.assertIn(PROFILE, help_result.stdout)
        self.assertIn("--dry-run", help_result.stdout)

    def test_keyed_diff_tracks_cells_added_and_removed_columns(self):
        changes = cell_changes([{"well": "A01", "allele": "KLH3", "dropped": ""}],
                               [{"well": "A01", "allele": "KLHL3"}], ["well"])
        self.assertEqual({c["column"] for c in changes}, {"allele", "dropped"})
        self.assertEqual(changes[0]["after"], "KLHL3")

    def test_duplicate_keys_refused_and_csv_barcode_parsed(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cell_changes([{"well": "A01"}, {"well": "A01"}], [], ["well"])
        self.assertEqual(tsv(b"Assay_Plate_Barcode,Plate_Map_Name\np1,m1\n", ",")[0]["Plate_Map_Name"], "m1")

    def test_publisher_accepts_only_expected_account_and_sso_admin_identity(self):
        valid = "arn:aws:sts::385009899373:assumed-role/AWSReservedSSO_AdministratorAccess_0123456789abcdef/user"
        self.assertEqual(check_identity({"Account": "385009899373", "Arn": valid}), valid)
        for account, arn in [("385009899373", "arn:aws:sts::385009899373:assumed-role/OtherRole/test"),
                             ("385009899373", "arn:aws:iam::385009899373:user/test"),
                             ("385009899373", valid.replace("AdministratorAccess", "ReadOnlyAccess")),
                             ("385009899373", valid.replace("0123456789abcdef", "invalid")),
                             ("123456789012", valid),
                             ("385009899373", valid.replace("385009899373", "123456789012"))]:
            with self.assertRaisesRegex(ValueError, "requires the verified"):
                check_identity({"Account": account, "Arn": arn})

    def test_remote_guard_supports_resume_but_rejects_third_party_changes(self):
        entry = {"key": "key", "after_sha256": sha(b"new"),
                 "remote_before": {"sha256": sha(b"old")}, "remote_version_id": "v1", "remote_etag": "e1"}
        self.assertEqual(check_remote(entry, {"VersionId": "v1", "ETag": "e1"}, b"old"), "needs_upload")
        self.assertEqual(check_remote(entry, {"VersionId": "v2", "ETag": "e2"}, b"new"), "already_equal")
        for obj, data in [({"VersionId": "v1", "ETag": "e1"}, b"unexpected"),
                          ({"VersionId": "v3", "ETag": "e1"}, b"old")]:
            with self.assertRaisesRegex(ValueError, "Remote changed"):
                check_remote(entry, obj, data)

    def test_snapshot_tamper_and_path_escape_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "file").write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_checked(root, {"path": "file", "sha256": sha(b"old")})
            with self.assertRaisesRegex(ValueError, "escapes"):
                read_checked(root, {"path": "../file", "sha256": sha(b"old")})

    def test_blocked_or_unapproved_manifest_cannot_authenticate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_json(root / "manifest.json", {"status": "blocked", "blockers": ["mismatch"]})
            data = (root / "manifest.json").read_bytes()
            with patch("publish_metadata.boto3.Session") as session:
                with self.assertRaisesRegex(ValueError, "approved"):
                    publish(root, "wrong-hash", "unused")
                with self.assertRaisesRegex(ValueError, "blockers"):
                    publish(root, sha(data), "unused")
                session.assert_not_called()

    def test_old_passed_manifest_cannot_bypass_semantic_blockers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_json(root / "manifest.json", {"status": "audit_passed_not_published", "blockers": []})
            digest = sha((root / "manifest.json").read_bytes())
            with patch("publish_metadata.validate", return_value={"status": "blocked"}), \
                 patch("publish_metadata.boto3.Session") as session:
                with self.assertRaisesRegex(ValueError, "final-identity validation"):
                    publish(root, digest, "unused")
                session.assert_not_called()

    def test_publisher_refuses_duplicate_or_out_of_scope_targets_before_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            targets = [f"batch{i}/platemap/map.txt" for i in range(24)]
            validation = {"status": "no_blockers_in_checked_rules",
                          "files": [{"path": "pm/" + target} for target in targets]}
            for wrong in [targets[:-1] + [targets[0]], targets[:-1] + ["2025_06_10_Batch_18/platemap/map.txt"]]:
                save_json(root / "manifest.json", {"status": "audit_passed_not_published", "blockers": [],
                          "platemaps": [{"relative_path": target} for target in wrong]})
                with patch("publish_metadata.validate", return_value=validation), \
                     patch("publish_metadata.PM", Path("pm")), patch("publish_metadata.boto3.Session") as session:
                    with self.assertRaisesRegex(ValueError, "exact eight-batch"):
                        publish(root, sha((root / "manifest.json").read_bytes()), "unused")
                    session.assert_not_called()

    def test_publish_conditional_write_readback_and_resume_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence, mirror = root / "evidence", root / "mirror"
            evidence.mkdir()
            entries, objects = [], {}
            for i in range(24):
                rel = Path(f"batch{i}/platemap/map.txt")
                target = root / "pm" / rel
                target.parent.mkdir(parents=True)
                target.write_bytes(b"new")
                local_mirror = mirror / rel
                local_mirror.parent.mkdir(parents=True)
                local_mirror.write_bytes(b"new")
                old = b"old" if i == 0 else b"new"
                entry = {"relative_path": str(rel), "bucket": "cellpainting-gallery",
                    "key": "cpg0020-varchamp/broad/workspace/metadata/platemaps/" + str(rel),
                    "after_sha256": sha(b"new"), "remote_before": {"path": f"old{i}", "sha256": sha(old)},
                    "remote_version_id": "v1", "remote_etag": "e1", "remote_headers": {}}
                entries.append(entry)
                (evidence / f"old{i}").write_bytes(old)
                objects[entry["key"]] = (old, "v1", "e1")
            save_json(evidence / "manifest.json", {"status": "audit_passed_not_published", "blockers": [],
                      "git_baseline": "a" * 40, "platemaps": entries, "files": [], "evidence_hashes": []})
            digest = sha((evidence / "manifest.json").read_bytes())
            writes = []
            def get_object(Bucket, Key, **kwargs):
                data, version, etag = objects[Key]
                if "VersionId" in kwargs:
                    self.assertEqual(kwargs["VersionId"], version)
                return {"Body": io.BytesIO(data), "VersionId": version, "ETag": etag}
            def put_object(**kwargs):
                self.assertEqual(kwargs["IfMatch"], objects[kwargs["Key"]][2])
                self.assertIn("ChecksumSHA256", kwargs)
                writes.append(kwargs["Key"])
                objects[kwargs["Key"]] = (kwargs["Body"], "v2", "e2")
                return {"VersionId": "v2", "ETag": "e2"}
            s3 = SimpleNamespace(get_object=get_object, put_object=put_object,
                meta=SimpleNamespace(service_model=SimpleNamespace(operation_model=lambda _: SimpleNamespace(
                    input_shape=SimpleNamespace(members={"IfMatch": None})))) )
            sts = SimpleNamespace(get_caller_identity=lambda: {"Account": "385009899373",
                "Arn": "arn:aws:sts::385009899373:assumed-role/AWSReservedSSO_AdministratorAccess_0123456789abcdef/offline-test"})
            session = SimpleNamespace(client=lambda kind, **kwargs: sts if kind == "sts" else s3)
            with patch("publish_metadata.ROOT", root), patch("publish_metadata.PM", Path("pm")), \
                 patch("publish_metadata.MIRROR", mirror), patch("publish_metadata.boto3.Session", return_value=session) as aws_session, \
                 patch("publish_metadata.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="(dryrun) upload: fixture\n", stderr="")) as cli, \
                 patch("publish_metadata.validate", return_value={"status": "no_blockers_in_checked_rules",
                       "files": [{"path": "pm/" + entry["relative_path"]} for entry in entries]}):
                with self.assertRaisesRegex(ValueError, "Only the explicitly authorized"):
                    publish(evidence, digest, "unapproved-profile", dry_run=True)
                aws_session.assert_not_called()
                with self.assertRaisesRegex(ValueError, "successful logged --dry-run"):
                    publish(evidence, digest)
                self.assertEqual(writes, [])
                publish(evidence, digest, dry_run=True)
                aws_session.assert_called_with(profile_name=PROFILE)
                command = cli.call_args.args[0]
                self.assertEqual(command[:3], ["aws", "s3", "cp"])
                self.assertEqual(command[-3:], ["--profile", PROFILE, "--dryrun"])
                self.assertEqual(writes, [])
                self.assertFalse((evidence / "publication_status.json").exists())
                self.assertFalse((evidence / "publication_receipts.jsonl").exists())
                preview = json.loads((evidence / "dry_run_status.json").read_text())
                self.assertFalse(preview["write_permissions_tested"])
                self.assertEqual(preview["audit_git_commit"], "a" * 40)
                # A failed later preview must invalidate the previous successful preview.
                cli.return_value = SimpleNamespace(returncode=1, stdout="", stderr="fixture CLI failure")
                with self.assertRaisesRegex(RuntimeError, "dry-run failed"):
                    publish(evidence, digest, dry_run=True)
                with self.assertRaisesRegex(ValueError, "Dry-run provenance"):
                    publish(evidence, digest)
                self.assertEqual(writes, [])
                cli.return_value = SimpleNamespace(returncode=0, stdout="", stderr="")
                publish(evidence, digest, dry_run=True)
                preview_path = evidence / "dry_run_status.json"
                preview = json.loads(preview_path.read_text())
                for key, invalid in [("manifest_sha256", "changed"), ("profile", "wrong"),
                                     ("publisher_sha256", "changed"), ("receipts_sha256", "changed"),
                                     ("pending_keys", [])]:
                    with self.subTest(tampered=key):
                        save_json(preview_path, {**preview, key: invalid})
                        with self.assertRaisesRegex(ValueError, "Dry-run provenance"):
                            publish(evidence, digest)
                        self.assertEqual(writes, [])
                save_json(preview_path, preview)
                publish(evidence, digest)
                publish(evidence, digest)
            self.assertEqual(len(writes), 1)
            status = json.loads((evidence / "publication_status.json").read_text())
            self.assertEqual(status["status"], "synchronized_at_readback")
            self.assertEqual(status["profile"], PROFILE)
            self.assertEqual(status["audit_git_commit"], "a" * 40)
            self.assertEqual(status["dry_run_status_sha256"], sha(preview_path.read_bytes()))

    def test_guarded_repair_preserves_original_and_rejects_stale_local_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            evidence.mkdir()
            rel = "2.snakemake_pipeline/inputs/metadata/oneperc_platemaps.tsv"
            target = root / rel
            target.parent.mkdir(parents=True)
            header = "gene_allele\tnode_type\timaging_plate_R1\n"
            old = (header + "ALK_Arg1275Gln\tallele\tB15A1A2P1_R1\n" * 8).encode()
            new = old.replace(b"\tallele\t", b"\tPC\t")
            target.write_bytes(old)
            (evidence / "old.tsv").write_bytes(old)
            (evidence / "new.tsv").write_bytes(new)
            save_json(evidence / "manifest.json", {"files": [{"repository_path": rel,
                      "current": {"path": "old.tsv", "sha256": sha(old)},
                      "replayed": {"path": "new.tsv", "sha256": sha(new)}}]})
            (evidence / "manifest.sha256").write_text(sha((evidence / "manifest.json").read_bytes()))
            with patch("audit_metadata.ROOT", root):
                repair_combined_tsv(evidence)
                self.assertEqual(target.read_bytes(), new)
                self.assertEqual((evidence / "old.tsv").read_bytes(), old)
                with self.assertRaisesRegex(ValueError, "changed since audit"):
                    repair_combined_tsv(evidence)


if __name__ == "__main__":
    unittest.main()
