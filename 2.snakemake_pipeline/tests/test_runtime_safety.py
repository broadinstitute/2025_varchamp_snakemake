"""Regression checks for independent runtime-review findings."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess import to_parquet as conversion


class RuntimeSafetyTests(unittest.TestCase):
    def test_conversion_publishes_only_success_and_reaps_on_interrupt(self):
        for mode in ["success", "failure", "interrupt"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "out.parquet"
                output.write_bytes(b"previous valid file")
                process = Mock()
                process.exitcode = 0 if mode == "success" else 1
                process.is_alive.return_value = mode == "interrupt"
                def make_process(**kwargs):
                    staged = Path(kwargs["args"][1])
                    self.assertNotEqual(staged, output)
                    def join():
                        staged.write_bytes(b"new valid file")
                        self.assertEqual(output.read_bytes(), b"previous valid file")
                        if mode == "interrupt":
                            process.join.side_effect = None
                            raise KeyboardInterrupt()
                    process.join.side_effect = join
                    return process
                with patch.object(conversion.mp, "get_context") as context:
                    context.return_value.Process.side_effect = make_process
                    if mode == "success":
                        conversion.convert_parquet("source.sqlite", str(output))
                        self.assertEqual(output.read_bytes(), b"new valid file")
                    else:
                        with self.assertRaises(KeyboardInterrupt if mode == "interrupt" else RuntimeError):
                            conversion.convert_parquet("source.sqlite", str(output))
                        self.assertEqual(output.read_bytes(), b"previous valid file")
                    if mode == "interrupt":
                        process.terminate.assert_called_once()
                        self.assertEqual(process.join.call_count, 2)
                self.assertEqual(list(Path(tmp).iterdir()), [output])

    def test_parent_death_watchdog(self):
        with patch.object(conversion.mp, "parent_process") as parent, \
             patch.object(conversion, "wait") as wait, patch.object(conversion.os, "_exit") as exit:
            conversion._stop_when_parent_exits()
            wait.assert_called_once_with([parent.return_value.sentinel])
            exit.assert_called_once_with(1)

    def test_launcher_rejects_duplicate_jobs_and_invalid_budgets(self):
        pipeline = Path(__file__).resolve().parents[1]
        for arguments in [["--parallel", "18", "18"], ["--parallel"]]:
            result = subprocess.run(["bash", "run_snakemake_pipeline.sh", *arguments], cwd=pipeline, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
        for relative in ["run_snakemake_pipeline.sh", "classification/RUN_CONTROL_GFP_CLASSIFICATION.sh"]:
            script = (pipeline / relative).read_text()
            self.assertNotIn("--nolock", script)
            line = next(line for line in script.splitlines() if line.startswith("export CUDA_VISIBLE_DEVICES="))
            result = subprocess.run(["bash", "-c", 'CUDA_VISIBLE_DEVICES=""; ' + line + '; printf "%s" "$CUDA_VISIBLE_DEVICES"'], capture_output=True)
            self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
