"""
Shared fixtures for the censor_core test suite.

Environment
-----------
CENSOR_CORE_MODELS        Directory containing the ONNX models (default: <repo>/models).
                          Expected layout:
                              640m.onnx                 NudeNet v3
                              pfld.onnx                 68-point face landmarks
                              yolo/yolo26n-seg.onnx     COCO segmentation (end2end)
                              yolo/8-11/yolo11n-seg.onnx  COCO segmentation (v8 layout; optional)
CENSOR_CORE_TEST_IMAGES   Directory containing bus.jpg and zidane.jpg
                          (default: the assets folder of the installed `ultralytics` package).

Run ``pytest --update-goldens`` to (re)generate the files in tests/golden/.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
TEST_IMAGES = ("bus.jpg", "zidane.jpg")
REQUIRED_MODELS = ("640m.onnx", "pfld.onnx", "yolo/yolo26n-seg.onnx")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-goldens",
        action="store_true",
        default=False,
        help="Overwrite the golden files in tests/golden/ with the current output.",
    )


# ------------------------------------------------------------------ discovery


def _models_dir() -> Path:
    return Path(os.environ.get("CENSOR_CORE_MODELS", REPO_ROOT / "models")).resolve()


def _images_dir() -> Path | None:
    if env := os.environ.get("CENSOR_CORE_TEST_IMAGES"):
        return Path(env).resolve()
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / "assets"


@pytest.fixture(scope="session")
def update_goldens(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--update-goldens"))


@pytest.fixture(scope="session")
def models_dir() -> Path:
    d = _models_dir()
    missing = [m for m in REQUIRED_MODELS if not (d / m).is_file()]
    if missing:
        pytest.skip(f"Models missing in {d}: {missing}. Set CENSOR_CORE_MODELS.")
    return d


@pytest.fixture(scope="session")
def images_dir() -> Path:
    d = _images_dir()
    if d is None or not all((d / n).is_file() for n in TEST_IMAGES):
        pytest.skip("Test images not found. Install ultralytics or set CENSOR_CORE_TEST_IMAGES.")
    return d


# ------------------------------------------------------------------ module


@pytest.fixture(scope="session")
def cc():
    """The installed censor_core module (never the source folder in the repo)."""
    import censor_core

    location = Path(censor_core.__file__).resolve()
    if REPO_ROOT / "censor_core" in location.parents:
        pytest.exit(
            f"Imported censor_core from the source tree ({location}); the compiled "
            "extension is not there. Run `pytest` (not `python -m pytest`) from an "
            "environment where the package is installed.",
            returncode=2,
        )
    return censor_core


@pytest.fixture(scope="session")
def workdir(tmp_path_factory: pytest.TempPathFactory, models_dir: Path) -> Path:
    """
    Run everything from a scratch directory with a ``models`` symlink.

    Some paths are relative to the CWD (e.g. ./data/stickers), so tests must
    not depend on where pytest is started.
    """
    d = tmp_path_factory.mktemp("cwd")
    (d / "models").symlink_to(models_dir, target_is_directory=True)
    old = Path.cwd()
    os.chdir(d)
    yield d
    os.chdir(old)


@pytest.fixture(scope="session")
def pipeline_config(workdir: Path, models_dir: Path) -> dict:
    """CPU pipeline equivalent to the v1 setup: NudeNet, person segmentation as BODY, eye landmarks."""
    return {
        "models": [
            {
                "name": "nudenet",
                "path": str(models_dir / "640m.onnx"),
                "resize": "rect",
                "agnostic_nms": True,
                "nms_iou": 0.75,
                "max_det": 0,
                "min_confidence": 0.05,
            },
            {
                "name": "people",
                "path": str(models_dir / "yolo" / "yolo26n-seg.onnx"),
                "resize": "stretch",
                "classes": ["person"],
                "labels": {"person": "BODY"},
                "min_confidence": 0.05,
            },
        ],
        "landmarks": {
            "path": str(models_dir / "pfld.onnx"),
            "run_on": {"FACE_FEMALE": "EYES_FEMALE", "FACE_MALE": "EYES_MALE"},
        },
    }


@pytest.fixture(scope="session")
def pipelines(cc, pipeline_config):
    """One sequential ('s') and one parallel ('p') pipeline for the whole session."""
    seq = cc.ImagePipeline(**pipeline_config, max_workers=2, mode="s")
    par = cc.ImagePipeline(**pipeline_config, max_workers=2, mode="p")
    seq.start()
    par.start()
    yield {"s": seq, "p": par}
    seq.stop()
    par.stop()
