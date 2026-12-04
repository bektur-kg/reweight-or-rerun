"""Manifest of model files: name, format, size and SHA-256.

Model files are too large for git. The manifest is what git tracks, and
`verify` proves that the file on disk is the file a result was computed with.
"""

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    return {}


def add_entry(manifest_path, name: str, file_path, fmt: str, source: str) -> dict:
    """Hash `file_path` and record it under `name`. Returns the new entry."""
    manifest_path, file_path = Path(manifest_path), Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    entry = {
        # Relative path, so the manifest works on any machine.
        "file": str(file_path.resolve().relative_to(manifest_path.resolve().parent)),
        "format": fmt,
        "source": source,
        "size_bytes": file_path.stat().st_size,
        "sha256": sha256_file(file_path),
    }
    manifest = _read(manifest_path)
    manifest[name] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return entry


def verify(manifest_path) -> list[str]:
    """Return the names whose file is missing or no longer matches its hash."""
    manifest_path = Path(manifest_path)
    bad = []
    for name, entry in sorted(_read(manifest_path).items()):
        f = manifest_path.parent / entry["file"]
        if not f.is_file() or sha256_file(f) != entry["sha256"]:
            bad.append(name)
    return bad


if __name__ == "__main__":
    failed = verify(sys.argv[1])
    print("OK" if not failed else "MISMATCH: " + ", ".join(failed))
    sys.exit(1 if failed else 0)
