"""Sticker overlays: categories (sub-folders of stickers_dir) and individual sticker files share one pool."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scenarios import _cfg

RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)  # BGR


@pytest.fixture(scope="module")
def stickers_dir(tmp_path_factory) -> Path:
    """plants/red.png, blue.png, a non-image and a JPEG in another folder."""
    d = tmp_path_factory.mktemp("stickers")
    (d / "plants").mkdir()
    (d / "other").mkdir()
    for path, color in ((d / "plants" / "red.png", RED), (d / "blue.png", BLUE), (d / "other" / "green.JPG", GREEN)):
        assert cv2.imwrite(str(path), np.full((32, 32, 3), color, np.uint8))
    (d / "notes.txt").write_text("not a sticker")
    return d


def _colors(pipeline, cc, image, stickers_dir: Path, overlay: dict) -> set[tuple[int, int, int]]:
    """Which sticker colors show up in the censored image."""
    config = _cfg(["FACE_MALE"], {"FACE_MALE": {"overlay": {"type": "sticker", "probability": 1.0, **overlay}}},
                  enable_overlays=True, stickers_dir=str(stickers_dir))
    job = pipeline.submit(cc.Job(image=image, config=config, use_cache=False)).wait()
    assert job.success, job.error
    assert job.result["detections"], "expected faces in the test image"
    pixels = job.result["image"].reshape(-1, 3)
    return {c for c in (RED, BLUE, GREEN) if (np.abs(pixels.astype(int) - c).max(axis=1) <= 2).any()}


@pytest.fixture
def zidane(images_dir):
    return cv2.imread(str(images_dir / "zidane.jpg"))


def test_individual_sticker_only(cc, pipelines, zidane, stickers_dir) -> None:
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, {"stickers": ["blue.png"]}) == {BLUE}


def test_individual_sticker_in_a_subfolder(cc, pipelines, zidane, stickers_dir) -> None:
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, {"stickers": ["other/green.JPG"]}) == {GREEN}


def test_categories_and_stickers_share_one_pool(cc, pipelines, zidane, stickers_dir) -> None:
    seen: set = set()
    for _ in range(30):
        seen |= _colors(pipelines["s"], cc, zidane, stickers_dir, {"categories": ["plants"], "stickers": ["blue.png"]})
        if seen == {RED, BLUE}:
            break
    assert seen == {RED, BLUE}


def test_duplicate_of_a_category_sticker_is_counted_once(cc, pipelines, zidane, stickers_dir) -> None:
    overlay = {"categories": ["plants"], "stickers": ["plants/red.png"]}
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, overlay) == {RED}


def test_missing_and_non_image_stickers_are_skipped(cc, pipelines, zidane, stickers_dir) -> None:
    overlay = {"stickers": ["missing.png", "notes.txt", "plants"]}
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, overlay) == set()


def test_without_categories_or_stickers_every_sticker_is_used(cc, pipelines, zidane, stickers_dir) -> None:
    seen: set = set()
    for _ in range(40):
        seen |= _colors(pipelines["s"], cc, zidane, stickers_dir, {})
        if seen == {RED, BLUE, GREEN}:
            break
    assert seen == {RED, BLUE, GREEN}


def test_stickers_key_does_not_warn(cc, stickers_dir, capfd) -> None:
    cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"overlay": {"type": "sticker", "stickers": ["blue.png"]}}}))
    assert "Unknown key" not in capfd.readouterr().err
