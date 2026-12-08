"""Recheck the 20 frozen classification inputs without loading profiles or running models."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

import psutil


def verify_pin(record):
    path = Path(record['path'])
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    observed = {'sha256': digest.hexdigest(), 'bytes': after.st_size, 'resolved_path': str(path.resolve())}
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f'Input changed while hashing: {path}'
    assert all(observed[k] == record[k] for k in observed), f'Input pin mismatch: {path}'
    return {'path': str(path), **observed, 'mtime_ns': after.st_mtime_ns}


def verify(root, destination):
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    base = root / '0.allele_data_qc/outputs/metadata_provenance/runtime_baselines_review_20261207'
    raw = (base / 'run_plan.json').read_bytes()
    plan = json.loads(raw)
    queued = json.loads((Path(plan['output_root']) / 'queue_receipts.jsonl').read_text().splitlines()[0])
    assert hashlib.sha256(raw).hexdigest() == queued['plan_sha256']
    assert plan['source_commit'] == queued['source_commit']
    head = subprocess.check_output(['git', '-C', plan['source_worktree'], 'rev-parse', 'HEAD'], text=True).strip()
    assert head == plan['source_commit']
    inputs = [record for job in plan['jobs'] for record in job['inputs']]
    assert len(inputs) == len({x['path'] for x in inputs}) == 20
    resources = {'host': socket.gethostname(), 'utc': datetime.now(timezone.utc).isoformat(),
                 'available_memory_bytes': psutil.virtual_memory().available, 'hash_workers': 2}
    with ThreadPoolExecutor(max_workers=2) as pool:
        observed = list(pool.map(verify_pin, inputs))
    result = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'resources_before': resources,
              'plan_sha256': queued['plan_sha256'], 'execution_source_commit': head,
              'verified_inputs': observed, 'total_bytes': sum(x['bytes'] for x in observed),
              'scope': 'Current bytes equal launch-plan pins; this does not retroactively attest original preprocessing helper lineage.'}
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(f'Verified {len(observed)} inputs, {result["total_bytes"]} bytes, source {head}')


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
