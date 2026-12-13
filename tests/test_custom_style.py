"""Custom censor styles: plugins built against censor_style_plugin.h, loaded from plugin_path."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from scenarios import _cfg

FILL = r'''
#include "censor_style_plugin.h"

extern "C" int cs_priority(void) { return 3; }

extern "C" int cs_validate(const cs_options* options, char* error, int error_size) {
    if (cs_option(options, "bad") != NULL)
        return cs_set_error(error, error_size, "bad is not allowed");
    return 0;
}

static void fill(cs_image* image, int value) {
    for (int y = 0; y < image->height; ++y)
        for (int x = 0; x < image->width * image->channels; ++x)
            image->data[y * image->stride + x] = (unsigned char)value;
}

extern "C" int cs_censor(cs_image* region, const cs_mask* mask, const cs_options* options,
                         const cs_context* context, char* error, int error_size) {
    if (cs_option_bool(options, "fail", 0))
        return cs_set_error(error, error_size, "asked to fail (label %s)", context->label);
    if (context->width != region->width || context->height != region->height || context->polygon_points < 3)
        return cs_set_error(error, error_size, "inconsistent context");
    fill(region, cs_option_int(options, "value", 77));
    return 0;
}

extern "C" int cs_inverse(cs_image* image, const cs_options* options, char* error, int error_size) {
    fill(image, cs_option_int(options, "value", 7));
    return 0;
}
'''

# Appends a line to the file in the `log` option for every call: counts how often an area is censored.
COUNT = r'''
#include <stdio.h>
#include "censor_style_plugin.h"

extern "C" int cs_censor(cs_image* region, const cs_mask* mask, const cs_options* options,
                         const cs_context* context, char* error, int error_size) {
    FILE* log = fopen(cs_option(options, "log"), "a");
    if (log == NULL)
        return cs_set_error(error, error_size, "cannot open the log");
    fprintf(log, "%s %d %d %d %d\n", context->label, context->x, context->y, context->width, context->height);
    fclose(log);
    return 0;
}
'''

NO_CENSOR = '#include "censor_style_plugin.h"\nextern "C" int something(void) { return 0; }\n'
NO_INVERSE = r'''
#include "censor_style_plugin.h"
extern "C" int cs_censor(cs_image*, const cs_mask*, const cs_options*, const cs_context*, char*, int) { return 0; }
'''
NO_ABI = r'''
extern "C" int cs_censor(void*, const void*, const void*, const void*, char*, int) { return 0; }
'''


def _compiler() -> str | None:
    return shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")


@pytest.fixture(scope="module")
def plugins(cc, tmp_path_factory) -> dict[str, str]:
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("plugins")
    built = {}
    for name, source in (("fill", FILL), ("count", COUNT), ("no_censor", NO_CENSOR), ("no_inverse", NO_INVERSE), ("no_abi", NO_ABI)):
        src = out / f"{name}.cpp"
        src.write_text(source)
        lib = out / f"{name}.so"
        subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC", f"-I{cc.plugin_include_dir()}",
                        str(src), "-o", str(lib)], check=True)
        built[name] = str(lib)
    return built


def _style(plugins, plugin="fill", **options) -> dict:
    return {"type": "custom", "name": plugin, "plugin_path": plugins[plugin], **options}


def test_header_is_shipped(cc) -> None:
    header = Path(cc.plugin_include_dir()) / "censor_style_plugin.h"
    assert header.is_file()
    assert cc.plugin_abi_version() == 1


# ------------------------------------------------ parsing ------------------------------------------------
@pytest.mark.parametrize("style", [
    {"type": "custom", "name": "fill"},
    {"type": "custom, fill"},
    {"type": " custom ,fill", "name": "fill"},
])
def test_valid_custom_styles(cc, plugins, style, capfd) -> None:
    cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": {**style, "plugin_path": plugins["fill"]}}}))
    assert "WARNING" not in capfd.readouterr().err


@pytest.mark.parametrize(("style", "message"), [
    ({"type": "custom", "plugin_path": "x"}, "needs a name"),
    ({"type": "custom, fill", "name": "other", "plugin_path": "x"}, "name different custom styles"),
    ({"type": "custom", "name": "fill"}, "has no plugin_path"),
    ({"type": "custom", "name": "fill", "plugin_path": "/nonexistent/fill.so"}, "can't load"),
])
def test_invalid_custom_styles_are_errors(cc, style, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": style}}))


def test_custom_styles_dir_is_a_known_key(cc, plugins, capfd) -> None:
    cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": _style(plugins)}},
                       custom_styles_dir="/some/folder"))
    assert "Unknown key" not in capfd.readouterr().err


def test_options_are_validated(cc, plugins) -> None:
    with pytest.raises(RuntimeError, match="invalid options: bad is not allowed"):
        cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": _style(plugins, bad=1)}}))


@pytest.mark.parametrize(("plugin", "message"), [
    ("no_censor", "has no cs_censor"),
    ("no_abi", "no known plugin ABI"),
])
def test_unusable_plugins_are_errors(cc, plugins, plugin, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        cc.Job(config=_cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": _style(plugins, plugin)}}))


def test_inverse_needs_cs_inverse(cc, plugins) -> None:
    with pytest.raises(RuntimeError, match="no cs_inverse"):
        cc.Job(config=_cfg(["FACE_MALE"], inverse_censor_style=_style(plugins, "no_inverse")))


# ------------------------------------------------ drawing ------------------------------------------------
@pytest.fixture
def zidane(images_dir):
    return cv2.imread(str(images_dir / "zidane.jpg"))


def _run(cc, pipelines, image, config):
    return pipelines["s"].submit(cc.Job(image=image, config=config, use_cache=False)).wait()


def test_censor_fills_only_the_area(cc, pipelines, plugins, zidane) -> None:
    config = _cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": _style(plugins, value=77), "shape": "rectangle",
                                                "width_area_safety": 0, "height_area_safety": 0}})
    job = _run(cc, pipelines, zidane.copy(), config)
    assert job.success, job.error
    out = job.result["image"]
    filled = (out == 77).all(axis=2)
    assert filled.sum() > 100, "expected the faces to be filled"
    assert np.array_equal(out[~filled], zidane[~filled])


def test_failing_censor_fails_the_job(cc, pipelines, plugins, zidane) -> None:
    config = _cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": _style(plugins, fail=True)}})
    job = _run(cc, pipelines, zidane.copy(), config)
    assert not job.success
    assert "custom style 'fill' failed: asked to fail (label FACE_MALE)" in job.error


def test_custom_inverse_style(cc, pipelines, plugins, zidane) -> None:
    config = _cfg(["FACE_MALE"], {"FACE_MALE": {"inverse": True}}, inverse_censor_style=_style(plugins, value=7))
    job = _run(cc, pipelines, zidane.copy(), config)
    assert job.success, job.error
    out = job.result["image"]
    assert (out[0, 0] == 7).all()
    assert (out != 7).any(axis=2).sum() > 100, "the inverse faces stay visible"


# ------------------------------------------------ merging overlapping areas ------------------------------------------------
# The two faces in zidane.jpg, grown until their areas overlap.
_WIDE_FACES = {"shape": "rectangle", "width_area_safety": 4.0, "height_area_safety": 0.5}


def _count_calls(cc, pipelines, plugins, zidane, tmp_path, **top) -> list[str]:
    tmp_path.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    style = {**_style(plugins, "count"), "log": str(log)}
    config = _cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": style, **_WIDE_FACES}}, **top)
    job = _run(cc, pipelines, zidane.copy(), config)
    assert job.success, job.error
    return log.read_text().splitlines() if log.exists() else []


def test_overlapping_areas_are_censored_once(cc, pipelines, plugins, zidane, tmp_path) -> None:
    (tmp_path / "styles" / "count").mkdir(parents=True)  # merge_overlapping_areas only takes installed styles
    separate = _count_calls(cc, pipelines, plugins, zidane, tmp_path / "a", custom_styles_dir=str(tmp_path / "styles"),
                            merge_overlapping_areas={"custom, count": False})
    assert len(separate) == 2, separate
    merged = _count_calls(cc, pipelines, plugins, zidane, tmp_path / "b")
    assert len(merged) == 1, merged
    # the one call covers both areas
    x, y, w, h = map(int, merged[0].split()[1:])
    for line in separate:
        sx, sy, sw, sh = map(int, line.split()[1:])
        assert x <= sx and y <= sy and sx + sw <= x + w and sy + sh <= y + h


def test_builtin_style_overlap_is_blurred_once(cc, pipelines, zidane) -> None:
    def run(**top):
        config = _cfg(["FACE_MALE"], {"FACE_MALE": {"censor_style": {"type": "blur", "strength": 31}, **_WIDE_FACES}},
                      **top)
        job = _run(cc, pipelines, zidane.copy(), config)
        assert job.success, job.error
        return job.result["image"]
    merged, separate = run(), run(merge_overlapping_areas={"blur": False})
    assert not np.array_equal(merged, separate), "the overlap is blurred twice only when merging is off"
    assert np.array_equal(merged, run(merge_overlapping_areas={"blur": True}))


@pytest.mark.parametrize("merge, warning", [
    ({"blurr": False}, "unknown censor style 'blurr' (did you mean 'blur'?)"),
    ({"custom, removed": False}, "'custom, removed' is not an installed custom style"),
    ({"blur": "no"}, "merge_overlapping_areas.blur must be true or false"),
    (["blur"], "merge_overlapping_areas must be a mapping"),
])
def test_bad_merge_entries_warn(cc, tmp_path, capfd, merge, warning) -> None:
    cc.Job(config=_cfg(["FACE_MALE"], merge_overlapping_areas=merge, custom_styles_dir=str(tmp_path)))
    assert warning in capfd.readouterr().err


def test_good_merge_entries_do_not_warn(cc, tmp_path, capfd) -> None:
    (tmp_path / "cartoon").mkdir()
    cc.Job(config=_cfg(["FACE_MALE"], custom_styles_dir=str(tmp_path),
                       merge_overlapping_areas={"blur": False, "pixel": True, " custom ,cartoon": False}))
    assert "WARNING" not in capfd.readouterr().err
