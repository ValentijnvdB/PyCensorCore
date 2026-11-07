"""
Censor configurations used by the golden tests.

Each scenario targets one code path. Some deliberately capture known v1 bugs so
that fixing them shows up as an explicit, reviewable golden diff:

  eyes            Eye detection runs on *unfiltered* face candidates and eyes get
                  a hard-coded score of 1.0, so low-confidence faces produce eye bars.
  margins         toBox() scales the safety margin by the box *position*
                  (center.x / center.y) rather than its size.
  faces_intersect_parallel
                  The parallel runner decides differently from the sequential one
                  whether to run body segmentation.
  full_body       Body segmentation does not filter on class, so non-person COCO
                  objects (bus, tie, ...) become "bodies".
  full_body_no_override
                  Without body_seg_override, the sequential runner never runs body
                  segmentation for FULL_BODY, so nothing is censored.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

_BASE: dict[str, Any] = {
    "default_censor_config": {
        "censor_style": {"type": "bar", "color": [0, 0, 0]},
        "min_probability": 0.3,
        "width_area_safety": 0.0,
        "height_area_safety": 0.0,
    },
    "inverse_censor_style": {"type": "blur", "strength": 31},
    "enable_overlays": False,
    "merge_overlapping_censor_boxes": False,
    "merge_overlapping_borders": False,
}


def _cfg(features: list[str], overrides: dict[str, Any] | None = None, **top: Any) -> dict[str, Any]:
    cfg = deepcopy(_BASE)
    cfg["features_to_censor"] = features
    if overrides:
        cfg["feature_overrides"] = overrides
    cfg.update(top)
    return cfg


FACES = ["FACE_FEMALE", "FACE_MALE"]

# name -> (pipeline mode, censor config)
SCENARIOS: dict[str, tuple[str, dict[str, Any]]] = {
    "faces_bar": ("s", _cfg(FACES, body_seg_override=False)),
    "faces_intersect": (
        "s",
        _cfg(FACES, {f: {"intersect_human": True, "censor_style": {"type": "pixel", "factor": 10}} for f in FACES}),
    ),
    "faces_intersect_parallel": (
        "p",
        _cfg(FACES, {f: {"intersect_human": True, "censor_style": {"type": "pixel", "factor": 10}} for f in FACES}),
    ),
    "full_body": (
        "s",
        _cfg(["FULL_BODY"], {"FULL_BODY": {"censor_style": {"type": "blur", "strength": 25}}}, body_seg_override=True),
    ),
    # FULL_BODY alone must trigger body segmentation, in both modes.
    "full_body_no_override": (
        "s",
        _cfg(["FULL_BODY"], {"FULL_BODY": {"censor_style": {"type": "blur", "strength": 25}}}),
    ),
    "full_body_no_override_parallel": (
        "p",
        _cfg(["FULL_BODY"], {"FULL_BODY": {"censor_style": {"type": "blur", "strength": 25}}}),
    ),
    "eyes": ("s", _cfg(["EYES_FEMALE", "EYES_MALE"], body_seg_override=False)),
    "margins": (
        "s",
        _cfg(
            ["FEET_COVERED"],
            {"FEET_COVERED": {"width_area_safety": 0.2, "height_area_safety": 0.2}},
            body_seg_override=False,
        ),
    ),
}

# Used for the per-image detection goldens: forces body segmentation and keeps
# everything the model returns so the raw detections can be compared.
DETECTION_CONFIG = _cfg(FACES, body_seg_override=True)
