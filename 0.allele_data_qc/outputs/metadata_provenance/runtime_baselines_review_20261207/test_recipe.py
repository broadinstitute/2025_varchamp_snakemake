"""Small fail-before-execution checks for the one-shot run recipe."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[3]
run = runpy.run_path(str(EVIDENCE / "run_reviewed_refresh.py"))["run"]


class RecipeTests(unittest.TestCase):
    def test_wrong_approval_or_batch_scope_cannot_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            source = ROOT / "2.snakemake_pipeline/outputs/reviewed_classification_20261207/source"
            plan = {"source_worktree": str(source),
                    "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
                    "jobs": [], "output_root": str(Path(tmp) / "outputs")}
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "hash"):
                run(path, "incorrect")
            with self.assertRaisesRegex(ValueError, "batch scope"):
                run(path, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertFalse(Path(plan["output_root"]).exists())


if __name__ == "__main__":
    unittest.main()
