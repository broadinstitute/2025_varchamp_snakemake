import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import capture_results
from verify_input_pins import verify_pin


class CaptureTests(unittest.TestCase):
    def test_input_pin_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.parquet'
            path.write_bytes(b'original')
            expected = {'path': str(path), 'resolved_path': str(path.resolve()),
                        'bytes': 8, 'sha256': hashlib.sha256(b'original').hexdigest()}
            self.assertEqual(verify_pin(expected)['sha256'], expected['sha256'])
            path.write_bytes(b'modified')
            with self.assertRaises(AssertionError):
                verify_pin(expected)

    def test_compact_export_is_exact_and_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'metrics.csv'
            source.write_bytes(b'Classifier_ID,AUROC\nfold1,0.7\n')
            with patch.object(capture_results, 'OUT', root):
                a = capture_results.archive(source, root / 'a.csv.gz', True)
                b = capture_results.archive(source, root / 'b.csv.gz', True)
            self.assertEqual(a['sha256'], b['sha256'])
            self.assertEqual(gzip.decompress((root / 'a.csv.gz').read_bytes()), source.read_bytes())
            self.assertEqual(a['original_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_existing_evidence_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / 'source', root / 'destination'
            source.write_bytes(b'new')
            destination.write_bytes(b'old')
            with patch.object(capture_results, 'OUT', root), self.assertRaises(FileExistsError):
                capture_results.archive(source, destination)
            self.assertEqual(destination.read_bytes(), b'old')

    def test_real_bundle_is_self_contained_and_hash_bound(self):
        path = capture_results.OUT / 'result_manifest.json'
        if not path.exists():
            self.skipTest('Capture results before checking the real bundle')
        manifest = json.loads(path.read_text())
        self.assertEqual(manifest['execution_source_commit'], capture_results.SOURCE)
        self.assertEqual(len(manifest['jobs']), 20)
        self.assertEqual(len(manifest['external_artifacts']), 220)
        for item in manifest['archived_files']:
            data = (capture_results.OUT / item['archived']).read_bytes()
            self.assertEqual(len(data), item['bytes'])
            self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])
            restored = gzip.decompress(data) if item['archived'].endswith('.gz') else data
            self.assertEqual(len(restored), item['original_bytes'])
            self.assertEqual(hashlib.sha256(restored).hexdigest(), item['original_sha256'])


if __name__ == '__main__':
    unittest.main()
