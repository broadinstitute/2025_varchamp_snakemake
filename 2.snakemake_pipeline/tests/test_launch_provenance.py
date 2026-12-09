"""Offline provenance checks, including a one-row annotation; no production or GPU jobs."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch_provenance as provenance


class LaunchProvenanceTests(unittest.TestCase):
    def commit_fixture(self, root):
        for command in [["init", "-q"], ["add", "."], ["-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture"]]:
            subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)

    def fixture(self, root):
        pipeline = root / "pipeline"
        config = pipeline / "inputs/configs/test_Batch_7.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({"Metadata_Batch": "test_Batch_7", "input_dir": "inputs", "output_dir": "outputs"}))
        metadata = pipeline / "inputs/metadata/platemaps/test_Batch_7/platemap"
        metadata.mkdir(parents=True)
        (metadata / "test.txt").write_text("well_position\tgene_allele\nA01\tKLHL3\n")
        (pipeline / "launch_provenance.py").write_bytes(Path(provenance.__file__).read_bytes())
        (root / "pyproject.toml").write_text("[project]\nname='fixture'\n")
        (root / "pixi.lock").write_text("fixture lock\n")
        profile = pipeline / "profile.parquet"
        profile.write_bytes(b"original input bytes")
        job = pipeline / "job.py"
        job.write_text("""import json, pathlib, sys
root = pathlib.Path.cwd()
launches = list(root.glob('outputs/launch_provenance/test_Batch_7/*/launch.json'))
assert len(launches) == 1, 'manifest must exist before child starts'
record = json.loads(launches[0].read_text())
assert record['files'] and record['launch_ready_utc']
(root / 'child_executed').touch()
if '--mutate' in sys.argv:
    (root / 'profile.parquet').write_bytes(b'changed during run')
if '--fail' in sys.argv:
    sys.exit(9)
""")
        self.commit_fixture(root)
        return pipeline, profile, job

    def test_manifest_precedes_child_and_hashes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, profile, job = self.fixture(Path(tmp))
            with patch.object(provenance, "PIPELINE", pipeline):
                code = provenance.run("7", [sys.executable, str(job), "--input_path", str(profile)])
            self.assertEqual(code, 0)
            evidence = next((pipeline / "outputs/launch_provenance/test_Batch_7").iterdir())
            raw = (evidence / "launch.json").read_bytes()
            self.assertEqual((evidence / "launch.json.sha256").read_text().split()[0], hashlib.sha256(raw).hexdigest())
            record = json.loads(raw)
            data = [r for r in record["files"] if r["kind"] == "data"][0]
            self.assertEqual(data["sha256"], hashlib.sha256(profile.read_bytes()).hexdigest())
            self.assertFalse(record["legacy_output_lineage_verified"])
            self.assertTrue(record["execution_inputs_match_commit"])
            self.assertEqual(json.loads((evidence / "completion.json").read_text())["status"], "completed_input_hash_checks")

    def test_platemap_content_change_invalidates_annotation_with_preserved_mtime(self):
        import pandas as pd
        real_pipeline = Path(provenance.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, _, _ = self.fixture(Path(tmp))
            metadata = pipeline / "inputs/metadata/platemaps/test_Batch_7"
            (metadata / "barcode_platemap.csv").write_text("Assay_Plate_Barcode,Plate_Map_Name\np1,test\n")
            database = pipeline / "inputs/single_cell_profiles/test_Batch_7/p1/p1.sqlite"
            database.parent.mkdir(parents=True)
            database.write_bytes(b"not converted in this test")
            raw = pipeline / "outputs/single_cell_profiles/test_Batch_7/p1_raw.parquet"
            raw.parent.mkdir(parents=True)
            pd.DataFrame({"Metadata_Well": ["A01"], "feature": [1.0]}).to_parquet(raw)
            snakefile = pipeline / "Snakefile"
            snakefile.write_text(f"import sys\nsys.path.insert(0, {str(real_pipeline)!r})\n"
                                 "configfile: 'inputs/configs/test_Batch_7.json'\n"
                                 f"include: {str(real_pipeline / 'rules/common.smk')!r}\n")
            target = "outputs/single_cell_profiles/test_Batch_7/p1_annotated.parquet"
            command = [sys.executable, "-m", "snakemake", "--snakefile", "Snakefile", "--cores", "1", target]
            first = subprocess.run(command, cwd=pipeline, text=True, capture_output=True)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            pm = metadata / "platemap/test.txt"
            original_stat = pm.stat()
            pm.write_text(pm.read_text().replace("KLHL3", "KLHL3_Cys164Phe"))
            os.utime(pm, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            dryrun = subprocess.run(command + ["--dry-run"], cwd=pipeline, text=True, capture_output=True)
            self.assertEqual(dryrun.returncode, 0, dryrun.stdout + dryrun.stderr)
            self.assertIn("params have changed", (dryrun.stdout + dryrun.stderr).lower())

    def test_sqlite_selection_matches_platemap_and_excludes_widefield(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, _, _ = self.fixture(Path(tmp))
            metadata = pipeline / "inputs/metadata/platemaps/test_Batch_7"
            (metadata / "barcode_platemap.csv").write_text("Assay_Plate_Barcode,Plate_Map_Name\np1,test\np1_widefield,test\n")
            for plate in ["p1", "p1_widefield", "unmapped"]:
                directory = pipeline / "inputs/single_cell_profiles/test_Batch_7" / plate
                directory.mkdir(parents=True)
                (directory / f"{plate}.sqlite").write_bytes(b"fixture SQLite input")
            binary = pipeline / "bin/snakemake"
            binary.parent.mkdir()
            binary.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nassert list(Path('outputs/launch_provenance').rglob('launch.json'))\n")
            binary.chmod(0o755)
            self.commit_fixture(Path(tmp))
            with patch.object(provenance, "PIPELINE", pipeline), patch.dict(os.environ, {"PATH": str(binary.parent) + os.pathsep + os.environ["PATH"]}):
                self.assertEqual(provenance.run("7", ["snakemake"]), 0)
            evidence = next((pipeline / "outputs/launch_provenance/test_Batch_7").iterdir())
            records = json.loads((evidence / "launch.json").read_text())["files"]
            data = [r for r in records if r["kind"] == "data"]
            self.assertEqual(len(data), 1)
            self.assertTrue(data[0]["path"].endswith("/p1/p1.sqlite"))

    def test_dirty_or_untracked_execution_code_prevents_child(self):
        for untracked in [False, True]:
            with self.subTest(untracked=untracked), tempfile.TemporaryDirectory() as tmp:
                pipeline, profile, job = self.fixture(Path(tmp))
                target = pipeline / "extra.py" if untracked else job
                target.write_text("raise RuntimeError('must never execute')\n")
                with patch.object(provenance, "PIPELINE", pipeline), self.assertRaisesRegex(RuntimeError, "Uncommitted execution input"):
                    provenance.run("7", [sys.executable, str(job), "--input_path", str(profile)])
                self.assertFalse((pipeline / "child_executed").exists())

    def test_changed_input_invalidates_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, profile, job = self.fixture(Path(tmp))
            with patch.object(provenance, "PIPELINE", pipeline), self.assertRaisesRegex(RuntimeError, "Input integrity"):
                provenance.run("7", [sys.executable, str(job), "--input_path", str(profile), "--mutate"])
            evidence = next((pipeline / "outputs/launch_provenance/test_Batch_7").iterdir())
            completion = json.loads((evidence / "completion.json").read_text())
            self.assertEqual(completion["status"], "failed_input_integrity")
            self.assertIn(str(profile), completion["changed_inputs"])

    def test_missing_input_prevents_child_and_nonzero_exit_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, profile, job = self.fixture(Path(tmp))
            with patch.object(provenance, "PIPELINE", pipeline):
                with self.assertRaises(FileNotFoundError):
                    provenance.run("7", [sys.executable, str(job), "--input_path", "missing.parquet"])
                self.assertFalse((pipeline / "child_executed").exists())
        with tempfile.TemporaryDirectory() as tmp:
            pipeline, profile, job = self.fixture(Path(tmp))
            with patch.object(provenance, "PIPELINE", pipeline):
                self.assertEqual(provenance.run("7", [sys.executable, str(job), "--input_path", str(profile), "--fail"]), 9)
            evidence = next((pipeline / "outputs/launch_provenance/test_Batch_7").iterdir())
            self.assertEqual(json.loads((evidence / "completion.json").read_text())["status"], "command_failed")


if __name__ == "__main__":
    unittest.main()
