"""Sticker overlays: `stickers` lists folders and/or single images of stickers_dir, which form one pool."""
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


def _seen(pipeline, cc, image, stickers_dir: Path, overlay: dict, expected: set, tries: int = 40) -> set:
    """All colors seen over several runs (stops early once `expected` is reached)."""
    seen: set = set()
    for _ in range(tries):
        seen |= _colors(pipeline, cc, image, stickers_dir, overlay)
        if seen == expected:
            break
    return seen


@pytest.fixture
def zidane(images_dir):
    return cv2.imread(str(images_dir / "zidane.jpg"))


@pytest.mark.parametrize(("entry", "color"), [("blue.png", BLUE), ("other/green.JPG", GREEN), ("plants", RED)])
def test_single_entry(cc, pipelines, zidane, stickers_dir, entry, color) -> None:
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, {"stickers": [entry]}) == {color}


def test_folders_and_images_share_one_pool(cc, pipelines, zidane, stickers_dir) -> None:
    overlay = {"stickers": ["plants", "blue.png"]}
    assert _seen(pipelines["s"], cc, zidane, stickers_dir, overlay, {RED, BLUE}) == {RED, BLUE}


def test_image_inside_a_listed_folder_is_counted_once(cc, pipelines, zidane, stickers_dir) -> None:
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, {"stickers": ["plants", "plants/red.png"]}) == {RED}


def test_missing_and_non_image_entries_are_skipped(cc, pipelines, zidane, stickers_dir) -> None:
    assert _colors(pipelines["s"], cc, zidane, stickers_dir, {"stickers": ["missing.png", "notes.txt", "nope"]}) == set()


def test_without_entries_every_sticker_is_used(cc, pipelines, zidane, stickers_dir) -> None:
    every = {RED, BLUE, GREEN}
    assert _seen(pipelines["s"], cc, zidane, stickers_dir, {}, every) == every


def test_deprecated_categories_are_added_to_stickers(cc, pipelines, zidane, stickers_dir, capfd) -> None:
    overlay = {"stickers": ["blue.png"], "categories": ["plants"]}
    assert _seen(pipelines["s"], cc, zidane, stickers_dir, overlay, {RED, BLUE}) == {RED, BLUE}
    assert "overlay 'categories' is deprecated" in capfd.readouterr().err


def test_stickers_key_does_not_warn(cc, capfd) -> None:
    cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"overlay": {"type": "sticker", "stickers": ["blue.png"]}}}))
    err = capfd.readouterr().err
    assert "Unknown key" not in err and "deprecated" not in err
