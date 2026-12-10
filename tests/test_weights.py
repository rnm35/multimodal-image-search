from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from imgsearch.encoders import weights


def test_weights_with_the_wrong_hash_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")

    def fake_download(repo: str, filename: str, revision: str) -> str:
        assert (repo, filename, revision) == ("org/model", "model.safetensors", "abc")
        return str(path)

    monkeypatch.setattr(weights, "hf_hub_download", fake_download)
    good = hashlib.sha256(b"weights").hexdigest()
    assert weights.HubFile("org/model", "abc", "model.safetensors", good).fetch() == path
    with pytest.raises(RuntimeError, match="unexpected SHA-256"):
        weights.HubFile("org/model", "abc", "model.safetensors", "0" * 64).fetch()
