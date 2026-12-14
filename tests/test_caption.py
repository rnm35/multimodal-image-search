"""Caption decoding, the caption service boundary and the API endpoint, with a fake model.
`tests/test_models.py` checks the real one against PyTorch."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from imgsearch import caption as caption_module
from imgsearch.caption import (
    END,
    IMAGE_SIZE,
    START,
    Caption,
    CaptionService,
    beam_search,
    greedy,
    pack_image,
    unpack_image,
)
from imgsearch.config import Settings

from .conftest import Corpus, image_bytes, solid

VOCAB = 8


def table_step(table: dict[tuple[int, ...], list[float]]) -> Any:
    """A decoder whose next-token log-probabilities depend on the caption so far."""

    def step(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        rows: list[npt.NDArray[np.float64]] = []
        sequences: list[list[int]] = ids.tolist()
        for seq in sequences:
            probs = table.get(tuple(seq[1:]), [1.0] * VOCAB)
            with np.errstate(divide="ignore"):  # log(0) = -inf: impossible tokens
                rows.append(np.log(np.asarray(probs, dtype=np.float64) / sum(probs)))
        out = np.full((len(rows), END + 1), -1e9, dtype=np.float32)
        for i, row in enumerate(rows):
            out[i, :VOCAB] = row[:VOCAB]
            out[i, END] = row[VOCAB] if len(row) > VOCAB else -1e9
        return out

    return step


# Greedy takes token 1 (0.6) and then is stuck with a weak ending; the beam finds 2 -> 3,
# whose product (0.4 * 0.9) beats 1 -> anything (0.6 * 0.5).
TABLE: dict[tuple[int, ...], list[float]] = {
    (): [0, 0.6, 0.4, 0, 0, 0, 0, 0, 0],
    (1,): [0, 0, 0, 0, 0.5, 0, 0, 0, 0.5],
    (1, 4): [0, 0, 0, 0, 0, 0, 0, 0, 1],
    (2,): [0, 0, 0, 0.9, 0, 0, 0, 0, 0.1],
    (2, 3): [0, 0, 0, 0, 0, 0, 0, 0, 1],
}


def test_greedy_takes_the_likeliest_token_each_step() -> None:
    # 1 first (0.6); then 4 and the end tie at 0.5 and the lower token id wins.
    assert greedy(table_step(TABLE)) == [START, 1, 4, END]


def test_beam_search_finds_the_better_whole_caption() -> None:
    assert beam_search(table_step(TABLE), beams=3) == [START, 2, 3, END]


def test_decoding_stops_at_the_token_limit() -> None:
    endless: dict[tuple[int, ...], list[float]] = {}  # uniform over 0..7, END impossible
    assert len(greedy(table_step(endless), max_tokens=5)) == 6
    assert len(beam_search(table_step(endless), beams=2, max_tokens=5)) == 6


def test_images_cross_the_boundary_as_small_pngs() -> None:
    big = solid("red", (3000, 2000))
    packed = pack_image(big)
    assert len(base64.b64decode(packed)) < 50_000
    back = unpack_image(packed)
    assert back.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert back.getpixel((10, 10)) == (220, 30, 30)
    with pytest.raises(ValueError, match="384x384 PNG"):
        unpack_image(base64.b64encode(image_bytes(solid("red"), "PNG")).decode())


class FakeCaptioner:
    def __init__(self, _: Path, **__: Any) -> None:
        self.calls: list[int] = []

    def caption(self, image: Image.Image, beams: int = 5) -> Caption:
        self.calls.append(beams)
        colour = "red" if image.getpixel((0, 0))[0] > 200 else "other"  # pyright: ignore[reportOptionalSubscript, reportIndexIssue]
        return Caption(f"a {colour} square", [START, END], {"image": 1.0, "decode": 2.0})


@pytest.fixture
def fake_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(caption_module, "Captioner", FakeCaptioner)


@pytest.mark.usefixtures("fake_blip")
def test_caption_service_validates_requests() -> None:
    service = CaptionService(Path("unused"))
    image = pack_image(solid("red"))
    assert service.handle({"op": "caption", "image": image, "beams": 3})["caption"] == (
        "a red square"
    )
    assert service.handle({"op": "info"}) == {"model": "blip-image-captioning-base"}
    for bad in (
        {"op": "nope"},
        {"op": "caption", "image": image, "beams": 9},
        {"op": "caption", "image": "not base64!"},
        {"op": "caption", "image": base64.b64encode(b"not an image").decode()},
    ):
        assert "error" in service.handle(bad)


@pytest.mark.usefixtures("fake_blip")
def test_caption_endpoint(corpus: Corpus) -> None:
    settings = Settings(data_dir=corpus.paths.root, caption="local")
    with TestClient(create_app(settings, service_factory=lambda _: corpus.service())) as client:
        files = {"image": ("x.jpg", image_bytes(solid("red", (900, 600))), "image/jpeg")}
        body = client.post("/api/v1/caption", files=files, data={"beams": "2"}).json()
        assert body["caption"] == "a red square"
        assert set(body["timings_ms"]) == {"image", "decode", "total"}
        assert client.post("/api/v1/caption", files=files, data={"beams": "6"}).status_code == 422
        bad = {"image": ("x.jpg", b"not an image", "image/jpeg")}
        assert client.post("/api/v1/caption", files=bad).json()["error"]["code"] == "invalid_image"


def test_caption_endpoint_off_by_default(corpus: Corpus) -> None:
    app = create_app(
        Settings(data_dir=corpus.paths.root), service_factory=lambda _: corpus.service()
    )
    with TestClient(app) as client:
        files = {"image": ("x.jpg", image_bytes(solid("red")), "image/jpeg")}
        response = client.post("/api/v1/caption", files=files)
        assert response.status_code == 503


def test_a_failing_caption_service_is_a_503(corpus: Corpus) -> None:
    settings = Settings(data_dir=corpus.paths.root, caption="http://127.0.0.1:9")
    settings = settings.model_copy(update={"caption_timeout_seconds": 2})
    with TestClient(create_app(settings, service_factory=lambda _: corpus.service())) as client:
        files = {"image": ("x.jpg", image_bytes(solid("red")), "image/jpeg")}
        response = client.post("/api/v1/caption", files=files)
        assert response.status_code == 503
        assert "unavailable" in response.json()["error"]["message"]


@pytest.mark.usefixtures("fake_blip")
def test_caption_app_over_events() -> None:
    with TestClient(create_app(Settings(role="caption"))) as client:
        image = pack_image(solid("blue"))
        for path in ("/internal/v1/caption", "/events"):
            reply = client.post(path, json={"op": "caption", "image": image}).json()
            assert reply["caption"] == "a other square"
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/api/v1/search/text", params={"q": "x"}).status_code == 404


def test_router_reaches_the_caption_app_over_http(
    corpus: Corpus, fake_blip: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app(Settings(role="caption"))) as caption_app:

        def through_app(target: str, model_dir: Path, timeout: float) -> Any:
            assert target == "http://caption"

            def call(request: dict[str, Any]) -> dict[str, Any]:
                return caption_app.post("/internal/v1/caption", json=request).json()

            return call

        import apps.api.main as api

        monkeypatch.setattr(api, "caption_client", through_app)
        settings = Settings(data_dir=corpus.paths.root, caption="http://caption")
        with TestClient(create_app(settings, service_factory=lambda _: corpus.service())) as client:
            out = io.BytesIO()
            solid("red", (1200, 800)).save(out, format="WEBP")
            files = {"image": ("x.webp", out.getvalue(), "image/webp")}
            assert client.post("/api/v1/caption", files=files).json()["caption"] == "a red square"
