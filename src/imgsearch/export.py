"""Export SigLIP 2 to ONNX (one graph for images, one for text) and BLIP (see below).
Needs the `models` dependency group (installed by default); serving needs only
onnxruntime."""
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


# --- BLIP captioning ----------------------------------------------------------------------
#
# Two graphs. `image.onnx` runs the vision transformer once and projects its 577 output
# tokens into every decoder layer's cross-attention keys and values. `text.onnx` takes the
# caption so far and those keys and values and returns the next token's logits. Without the
# split, each decoding step re-projected the image tokens for every beam (about 0.5 s a
# step for 5 beams on 2 threads); the caption itself is short, so its self-attention is
# simply recomputed each step instead of cached.

_BLIP_REPO = "Salesforce/blip-image-captioning-base"
_BLIP_REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
BLIP_FILES = {
    "config.json": "f7846f82f4e2c4a2ccbab9ae8b0e44873540a271a76a1288effd078180c13a82",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "pytorch_model.bin": "d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767",
}


def load_blip() -> Any:
    """BLIP base from the pinned files, weights read as tensors only."""
    from transformers import BlipConfig, BlipForConditionalGeneration

    from .encoders.weights import HubFile

    paths = {
        name: HubFile(_BLIP_REPO, _BLIP_REVISION, name, digest).fetch()
        for name, digest in BLIP_FILES.items()
    }
    model = BlipForConditionalGeneration(BlipConfig.from_json_file(paths["config.json"]))
    state = torch.load(paths["pytorch_model.bin"], map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Position ids are buffers rebuilt at init, saved by some versions and not others.
    if [k for k in [*missing, *unexpected] if not k.endswith("position_ids")]:
        raise RuntimeError(f"BLIP weights do not fit: {missing} {unexpected}")
    return model.eval()


class _BlipImage(torch.nn.Module):
    """pixels (b, 3, 384, 384) -> cross-attention keys and values, (layers * 2, b, heads,
    tokens, head size): layer n's keys at 2n, its values at 2n + 1."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.vision = model.vision_model
        self.layers = model.text_decoder.bert.encoder.layer
        self.heads = model.config.text_config.num_attention_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = self.vision(pixel_values=x)[0]
        b, n, d = image.shape
        out: list[torch.Tensor] = []
        for layer in self.layers:
            cross = layer.crossattention.self
            for proj in (cross.key, cross.value):
                out.append(proj(image).view(b, n, self.heads, d // self.heads).transpose(1, 2))
        return torch.stack(out)


class _BlipText(torch.nn.Module):
    """caption so far (b, length) and the image's keys and values (batch 1, shared by every
    beam) -> logits for the next token (b, vocabulary)."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        bert = model.text_decoder.bert
        self.embeddings = bert.embeddings
        self.layers = bert.encoder.layer
        self.head = model.text_decoder.cls
        self.heads = model.config.text_config.num_attention_heads

    def _attend(
        self, module: Any, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
    ) -> torch.Tensor:
        b, length, d = x.shape
        q = module.self.query(x).view(b, length, self.heads, d // self.heads).transpose(1, 2)
        context = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        context = context.transpose(1, 2).reshape(b, length, d)
        return module.output(context, x)  # dense, then LayerNorm(context + x)

    def forward(self, ids: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(input_ids=ids)
        b, length, d = x.shape
        for n, layer in enumerate(self.layers):
            own = layer.attention.self
            k = own.key(x).view(b, length, self.heads, d // self.heads).transpose(1, 2)
            v = own.value(x).view(b, length, self.heads, d // self.heads).transpose(1, 2)
            x = self._attend(layer.attention, x, k, v, causal=True)
            image_k = cross[2 * n].expand(b, -1, -1, -1)
            image_v = cross[2 * n + 1].expand(b, -1, -1, -1)
            x = self._attend(layer.crossattention, x, image_k, image_v, causal=False)
            x = layer.output(layer.intermediate(x), x)
        return self.head(x[:, -1, :])


def export_blip(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = load_blip()
    from .encoders.weights import HubFile

    tokenizer = HubFile(_BLIP_REPO, _BLIP_REVISION, "tokenizer.json", BLIP_FILES["tokenizer.json"])
    shutil.copyfile(tokenizer.fetch(), out / "tokenizer.json")
    with torch.inference_mode():
        pixels = torch.from_numpy(
            np.random.default_rng(0).standard_normal((1, 3, 384, 384)).astype(np.float32)
        )
        cross = _BlipImage(model)(pixels)
        ids = torch.tensor([[30522, 1037, 2158], [30522, 1037, 3899]], dtype=torch.long)
        torch.onnx.export(
            _BlipImage(model).eval(),
            (pixels,),
            str(out / "image.onnx"),
            input_names=["x"],
            output_names=["cross"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=16)}},
            opset_version=20,
            dynamo=True,
            external_data=True,
        )
        torch.onnx.export(
            _BlipText(model).eval(),
            (ids, cross),
            str(out / "text.onnx"),
            input_names=["ids", "cross"],
            output_names=["logits"],
            dynamic_shapes={
                "ids": {
                    0: torch.export.Dim("beams", min=1, max=16),
                    1: torch.export.Dim("length", min=1, max=64),
                },
                "cross": {},
            },
            opset_version=20,
            dynamo=True,
            external_data=True,
        )
