"""Map released (path-redacted) files to the SHA-256 of their originals."""
import hashlib
import json
from pathlib import Path

_TABLE = Path(__file__).resolve().parent.parent / "REDACTIONS.json"


def original_sha256(path):
    """SHA-256 of the original of `path`; the plain digest if it was not redacted."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    files = json.loads(_TABLE.read_text(encoding="utf-8"))["files"]
    return {r["released_sha256"]: r["original_sha256"] for r in files}.get(digest, digest)
