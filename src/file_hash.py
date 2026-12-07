"""Streamed SHA-256 of a file; result files reach several GB, so they are never read whole."""
import hashlib
from pathlib import Path

BLOCK=1<<24


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(BLOCK),b''):digest.update(block)
    return digest.hexdigest()
