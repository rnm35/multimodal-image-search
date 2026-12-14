"""Model weights pinned to an exact Hugging Face revision and SHA-256. Files are safetensors
and JSON, which cannot run code when loaded, with one exception: BLIP is published only as
a pickled checkpoint, which the export reads with `torch.load(weights_only=True)` (tensors
only; anything else is refused)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]


@dataclass(frozen=True)
class HubFile:
    repo: str
    revision: str
    filename: str
    sha256: str

    def fetch(self) -> Path:
        """Local path of the file, downloaded if needed. Raises if its hash is wrong."""
        path = Path(hf_hub_download(self.repo, self.filename, revision=self.revision))
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != self.sha256:
            raise RuntimeError(f"{self.repo}/{self.filename}: unexpected SHA-256 {digest}")
        return path
