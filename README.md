# CensorCore
CensorCore is a Python module (C++ with pybind11 and ONNX Runtime) that censors images and videos
with any combination of YOLO models: body-part detectors, face or license-plate models, person
segmentation, cascades of one model on the crops of another, and eye landmarks.

Coming from 1.x? See [MIGRATION.md](MIGRATION.md).

- [Quick start](#quick-start)
- [Pipeline config](#pipeline-config-pipelineyml) — which models to load
- [Censor config](#censor-config) — what to censor and how
- [Results](#results)
- [Building from source](#building-from-source)

## Quick start

```python
import cv2
import censor_core as cc

config = cc.load_censor_config("examples/censor_config.yml")

with cc.ImagePipeline.from_yaml("examples/pipeline.yml", max_workers=4) as pipeline:
    job = pipeline.submit(cc.Job(image=cv2.imread("in.jpg"), config=config, output_path="out.jpg")).wait()
    if not job.success:
        print(job.error)

# Videos (needs ffmpeg/ffprobe on PATH)
with cc.VideoPipeline.from_yaml("examples/pipeline.yml") as video:
    job = video.submit(cc.VideoJob("in.mp4", "out.mp4", config=config, censor_fps=15))
```

Two files drive everything:

| File | Loaded | Contents |
|---|---|---|
| `pipeline.yml` | once, when the pipeline is created | the models and devices |
| censor config | with every job | which labels to censor, styles, shapes |

Models run on demand: a model only runs when the job's censor config uses one of its labels.

## Pipeline config (pipeline.yml)

See [`examples/pipeline.yml`](examples/pipeline.yml). Relative paths are relative to the file.
`ImagePipeline(models=[...], landmarks={...}, device="cpu")` accepts the same structure as Python
objects (relative paths are then relative to the working directory).

```yaml
device: cuda:0
models:
  - name: nudenet
    path: models/640m.onnx
    resize: rect
    min_confidence: 0.05
  - name: people
    path: models/yolo/yolo26n-seg.onnx
    classes: [person]
    labels: {person: BODY}
  - name: plates                 # cascade: runs on crops of cars
    path: models/plates.onnx
    run_on: [car]
landmarks:
  path: models/pfld.onnx
  run_on: {FACE_FEMALE: EYES_FEMALE, FACE_MALE: EYES_MALE}
```

Supported models: YOLOv8/v11 and end-to-end YOLOv10/YOLO26 ONNX exports, detect or segment.
Class names, input size and output layout are read from the model's metadata.

**Top level**

| Key | Default | |
|---|---|---|
| `device` | `cpu` | default device for every model: `cpu`, `cuda` or `cuda:N` |
| `threads` | `auto` | default ONNX Runtime CPU threads per model: a number, or `auto` (CPU models split the logical cores evenly; GPU models get 1) |
| `models` | required | list of models (below) |
| `landmarks` | none | optional eye-landmark stage (below) |

**Each model**

| Key | Default | |
|---|---|---|
| `path` | required | the `.onnx` file |
| `name` | file name | stage name in results and caches; must be unique |
| `device` | top-level `device` | |
| `classes` | all | keep only these classes, by name or id |
| `labels` | | rename classes, e.g. `{person: BODY}` |
| `label_prefix` | | prepended to every class name not in `labels` |
| `min_confidence` | `0.25` | score floor; keep it at or below every `min_probability` |
| `resize` | `letterbox` | `letterbox`, `stretch`, or `rect` (keep aspect ratio, pad to a multiple of 32; dynamic-input models only) |
| `imgsz` | model metadata, else 640 | input size of dynamic-input models; a job's `size` overrides it for whole-image runs |
| `nms_iou` | `0.7` | NMS overlap threshold (YOLOv8/v11 layout) |
| `agnostic_nms` | `false` | NMS across classes instead of per class |
| `max_det` | `300` | maximum detections per image; `0` = no limit |
| `mask_threshold` | `0.5` | segmentation mask threshold |
| `names` | model metadata | class names, for models exported without them |
| `layout` | `auto` | `auto`, `v8` or `end2end` |
| `run_on` | | cascade: run on crops of these labels instead of the whole image |
| `crop_padding` | `0.1` | cascade: grow each crop by this fraction (half on each side) |
| `threads` | top-level `threads` | CPU threads for this model |

Every label must be unique across all models; a collision is an error. Use `labels` or
`label_prefix` to rename.

**landmarks**

| Key | Default | |
|---|---|---|
| `path` | required | PFLD 68-point landmark model |
| `run_on` | required | face label → eye label it produces |
| `min_face_score` | `0.05` | faces below this score are skipped |
| `device` | top-level `device` | |
| `threads` | top-level `threads` | CPU threads for the landmark model |

**Pipeline options** (Python): `max_workers` (CPU threads, default 4) and `mode`. In mode `'s'`
models run one at a time, and a model only used by `clip_to` runs only when a detection needs
clipping. In mode `'p'` independent models run in parallel.

## Censor config

See [`examples/censor_config.yml`](examples/censor_config.yml). Load it with
`cc.load_censor_config(path)` (returns a dict you can modify) and pass it as `Job(config=...)`.
Unknown or misspelled keys and labels print a warning with a suggestion.

**Top level**

| Key | Default | |
|---|---|---|
| `features_to_censor` | required | labels to censor |
| `default_censor_config` | required | censor box (below) used for every label |
| `feature_overrides` | | per-label censor box keys that replace the defaults |
| `inverse_censor_style` | blur 31 | style for the area *outside* `inverse` boxes (`blur`, `pixel`, `bar`, or `custom` with `cs_inverse`) |
| `force_inverse_censor` | `false` | apply the inverse style even when no box is `inverse` |
| `merge_overlapping_borders` | `false` | draw one border around overlapping shapes |
| `enable_overlays` | `true` | draw text/sticker overlays |
| `enable_watermark` | `false` | add a small "Censored using CensorTool" mark |
| `stickers_dir` | `./data/stickers` | root folder for sticker overlays |

**Censor box** (`default_censor_config` and each entry in `feature_overrides`)

| Key | Default | |
|---|---|---|
| `censor_style` | required in the default | see styles below |
| `min_probability` | `0.5` | minimum detection score to censor |
| `shape` | `default` | `default` (outline if the detection has one, else its box), `mask` (outline; segmentation labels only), `ellipse`, `circle`, `rectangle` |
| `clip_to` | | keep the shape inside these segmentation labels' outlines, e.g. `[BODY]` |
| `width_area_safety`, `height_area_safety` | `0.1` | grow the shape by this fraction (half on each side) |
| `time_safety` | `0` | video: seconds the censor stays up around its frame |
| `inverse` | `false` | censor everything except this shape (with `inverse_censor_style`) |
| `border` | | `{color: [r, g, b], thickness: N}` |
| `overlay` | | `{type: text, values: [...], probability, color, thickness, font_scale, font}` or `{type: sticker, stickers: [...], probability}`; `stickers` lists folders (every image in them, subfolders included) and/or single images, relative to `stickers_dir`; empty: every sticker. `categories` is deprecated and added to `stickers` |

A `clip_to` target uses its own `min_probability`, taken from `feature_overrides` even when the
target is not censored itself.

**Styles**

| `type` | Keys |
|---|---|
| `blur` | `strength` (default 31) |
| `pixel` | `factor` (default 20) |
| `bar` | `color` `[r, g, b]` or `[r, g, b, a]` |
| `debug` | `color`; draws the bounding rectangle with label and score |
| `ai_remove` | `comfy_host`, `comfy_port`, `comfy_workflow` (inpainting through ComfyUI) |
| `custom` | `name`, `plugin_path` (a compiled plugin, see below), and the plugin's own options. Also written `type: "custom, <name>"` |

**Custom styles (plugins)**

A custom style is a shared library with the plain-C interface of
[`censor_style_plugin.h`](censor_core/include/censor_style_plugin.h) (shipped in the package:
`censor_core.plugin_include_dir()`). It defines `cs_censor` and optionally `cs_validate`, `cs_inverse` and
`cs_priority`. `cs_censor` gets a copy of the area's bounding rectangle and a mask of its outline, and only the
masked pixels are copied back. Options (the other keys) are read with `cs_option`, `cs_option_int`,
`cs_option_double` and `cs_option_bool`. Build one with:

```bash
c++ -std=c++17 -O2 -shared -fPIC -I"$(python -c 'import censor_core; print(censor_core.plugin_include_dir())')" \
    style.cpp -o style.so
```

A plugin that can't be loaded, or options that `cs_validate` rejects, make the config invalid; a non-zero return
from `cs_censor` fails the job. Plugins are loaded once per path and never unloaded (load a changed plugin from a
new path). A plugin runs inside the process with its permissions: only load plugins you trust. Linux and macOS only.

## Results

`Job.result` is `None` until the job is done, then:

```python
{
    "image": ndarray,            # censored BGR image
    "output_path": str | None,
    "detections": [              # every detection, in pipeline order
        {"id": 0, "label": "FACE_MALE", "score": 0.81, "box": (x, y, w, h),
         "polygons": [],         # outline parts (segmentation models, eyes), largest first
         "model": "nudenet",     # stage that produced it
         "parent": None},        # id of the detection it was found in (cascades, eyes)
    ],
    "cached_models": [],         # stages whose results came from the cache
}
```

A `Job` without a config runs every model and returns the detections uncensored. With
`cache_base_dir` set, results are cached per model; changing one model's settings only reruns that
model. Cache files are named after the content: an image after its pixels (`<hash>`), a video after
its file (`<hash>.video.bin`), so the same video under another name or in another folder finds its
cache, and two different videos with the same name never share one.

### Video progress and cancel

`VideoPipeline.submit(job)` fills in the `VideoJob` you pass (and returns it). While it runs,
another thread can follow it and stop it:

```python
import threading

job = cc.VideoJob("in.mp4", "out.mp4", config=cfg)
threading.Thread(target=vp.submit, args=(job,)).start()

job.phase         # None, then 'detecting', 'censoring', 'encoding', 'done'
job.frames_done   # frames finished in the current phase
job.frames_total  # frames in the current phase (0 when unknown, e.g. while encoding)
job.cancel()      # stops within a fraction of a second: success=False, error == "cancelled"
```

A cancelled job leaves no output file or temporary AVI behind. The frames it already detected are
saved to the cache (also when a job fails), so the next job for the same video only detects the
frames still missing. `phase` is `"done"` after every finish, also after an error or a cancel.

`ImagePipeline.graph.stage(model).polygons` tells whether a model outputs polygons (segmentation),
e.g. to check that `shape: mask` and `clip_to` use segmentation labels before running a job.

To run a single model directly, use `cc.YoloModel(path, classes=[...], min_confidence=...)` and its
`detect(image)`; `names`, `labels`, `task`, `layout` and `input_size` describe the model.

## Building from source

### Prerequisites
- CMake 3.21+
- A C++20 compiler (GCC 11+, Clang 14+, MSVC 19.30+)
- Python 3.10+
- CUDA Toolkit 11.8+ (only for the GPU build)
- `ffmpeg` and `ffprobe` on `PATH` (runtime, for video)

### Dependencies

**C++ Dependencies**
- [OpenCV4](https://github.com/opencv/opencv)
- [Clipper2](https://github.com/AngusJohnson/Clipper2)
- [yaml-cpp](https://github.com/jbeder/yaml-cpp)
- [nlohmann/json](https://github.com/nlohmann/json) 3.x

**Python Dependencies**
- `scikit-build-core`
- `pybind11`
- `onnxruntime` or `onnxruntime-gpu`
- `numpy`

Install into your environment with:
```bash
pip install scikit-build-core pybind11 onnxruntime numpy
```
or for the GPU variant:
```bash
pip install scikit-build-core pybind11 onnxruntime-gpu numpy
```

### Installation
```bash
git clone https://github.com/ValentijnvdB/PyCensorCore.git
cd PyCensorCore
pip install .                       # GPU build
CENSOR_CORE_CUDA=0 pip install .    # CPU-only build
```

If CMake picks up the wrong copy of a dependency (for example a shared `yaml-cpp` from an
active conda environment that is not on the runtime library path), point it at the right one:
```bash
pip install . --config-settings=cmake.define.yaml-cpp_DIR=/usr/local/lib/cmake/yaml-cpp
```

### Verify
```bash
cd /tmp && python -c "import censor_core; print('OK')"
```
Run this outside the repository: inside it, the `censor_core/` source folder shadows the installed package.

## Tests
```bash
pip install pytest
pytest
```
The tests need the models in `./models` (or `$CENSOR_CORE_MODELS`): `640m.onnx`, `pfld.onnx` and
`yolo/yolo26n-seg.onnx`; `yolo/8-11/yolo11n-seg.onnx` is optional. Test images are taken from the
`ultralytics` package (or `$CENSOR_CORE_TEST_IMAGES`); with `ultralytics` installed, YOLO decoding is
also compared against Ultralytics' own predictions. Regenerate the golden files with
`pytest --update-goldens` and review the diff.
