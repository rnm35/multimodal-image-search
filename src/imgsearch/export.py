"""Export SigLIP 2 to ONNX: one graph for images, one for text. Needs the `models`
dependency group (installed by default); serving needs only onnxruntime."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .encoders.siglip import Siglip2Encoder
from .encoders.siglip_text import CONTEXT_LENGTH, TOKENIZER

# The graph and its weights (`<name>.onnx.data`) are separate files, so onnxruntime can
# memory-map the weights instead of copying them into the process.
GRAPHS = ("image", "text")


class _Tower(torch.nn.Module):
    def __init__(self, model: Any, kind: str) -> None:
        super().__init__()
        self.model = model
        self.kind = kind

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "image":
            return self.model.encode_image(x)
        return self.model.encode_text(x)


def export_siglip2(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = Siglip2Encoder().torch_model
    examples = {
        "image": torch.from_numpy(
            np.random.default_rng(0).uniform(-1, 1, (2, 3, 224, 224)).astype(np.float32)
        ),
        "text": torch.ones((2, CONTEXT_LENGTH), dtype=torch.long),
    }
    shutil.copyfile(TOKENIZER.fetch(), out / "tokenizer.json")
    for kind in GRAPHS:
        with torch.inference_mode():
            torch.onnx.export(
                _Tower(model, kind).eval(),
                (examples[kind],),
                str(out / f"{kind}.onnx"),
                input_names=["x"],
                output_names=["features"],
                dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=256)}},
                opset_version=20,
                dynamo=True,
                external_data=True,
            )


def shrink_vocabulary(source: Path, out: Path) -> None:
    """Copy the export with the text model's 256k-token table stored as int8, which halves
    the text model's size. The rest stays float32: int8 matrix multiplications ruin the
    image vectors (mean cosine 0.78 against float32)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    for name in ("image.onnx", "image.onnx.data", "tokenizer.json"):
        shutil.copyfile(source / name, out / name)
    quantize_dynamic(
        source / "text.onnx",
        out / "text.onnx",
        op_types_to_quantize=["Gather"],
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )
