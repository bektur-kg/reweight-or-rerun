import hashlib
import json

import pytest

from ror.manifest import add_entry, sha256_file, verify


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    assert sha256_file(f) == hashlib.sha256(b"hello").hexdigest()


def test_verify_is_empty_when_files_are_untouched(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    manifest = tmp_path / "manifest.json"
    entry = add_entry(manifest, "m-fp16", f, fmt="FP16", source="test")
    assert entry["size_bytes"] == 7
    assert verify(manifest) == []


def test_verify_reports_a_modified_file(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    manifest = tmp_path / "manifest.json"
    add_entry(manifest, "m-fp16", f, fmt="FP16", source="test")
    f.write_bytes(b"changed")
    assert verify(manifest) == ["m-fp16"]


def test_verify_reports_a_missing_file(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    manifest = tmp_path / "manifest.json"
    add_entry(manifest, "m-fp16", f, fmt="FP16", source="test")
    f.unlink()
    assert verify(manifest) == ["m-fp16"]


def test_add_entry_for_missing_file_leaves_manifest_unchanged(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({}))
    with pytest.raises(FileNotFoundError):
        add_entry(manifest, "ghost", tmp_path / "nope.gguf", fmt="Q8_0", source="test")
    assert json.loads(manifest.read_text()) == {}


def test_paths_are_stored_relative_to_the_manifest(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    manifest = tmp_path / "manifest.json"
    entry = add_entry(manifest, "m-fp16", f, fmt="FP16", source="test")
    assert entry["file"] == "m.gguf"
