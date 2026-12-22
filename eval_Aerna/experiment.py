"""Shared experiment identity; the client validates server metadata without loading weights."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
settings = json.loads((root / 'experiment.json').read_text())


def verify_checkpoint(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != settings['sha256']:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
    return digest
