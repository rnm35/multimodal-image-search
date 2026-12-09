from __future__ import annotations

import pytest
from PIL import Image

from imgsearch.colours import COLOUR_NAMES, dominant_colours, name_colour

from .conftest import COLOURS, solid, split


@pytest.mark.parametrize(
    ("rgb", "name"),
    [
        ((220, 30, 30), "red"),
        ((240, 140, 20), "orange"),
        ((240, 220, 40), "yellow"),
        ((30, 170, 60), "green"),
        ((30, 200, 210), "cyan"),
        ((30, 60, 220), "blue"),
        ((130, 40, 200), "purple"),
        ((240, 80, 180), "pink"),
        ((120, 70, 30), "brown"),
        ((10, 10, 10), "black"),
        ((128, 128, 128), "grey"),
        ((250, 250, 250), "white"),
    ],
)
def test_name_colour(rgb: tuple[int, int, int], name: str) -> None:
    assert name_colour(rgb) == name
    assert name in COLOUR_NAMES


@pytest.mark.parametrize("colour", list(COLOURS))
def test_solid_image_is_one_colour(colour: str) -> None:
    assert dominant_colours(solid(colour)) == {colour: 1.0}


def test_two_halves() -> None:
    shares = dominant_colours(split("red", "blue"))
    assert set(shares) == {"red", "blue"}
    assert shares["red"] == pytest.approx(0.5, abs=0.05)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)


def test_deterministic_and_sorted() -> None:
    img = Image.effect_noise((64, 64), 80).convert("RGB")
    first = dominant_colours(img)
    assert first == dominant_colours(img)
    assert list(first.values()) == sorted(first.values(), reverse=True)
