# Migrating from censor_core 1.x to 2.0

2.0 makes censor_core model-agnostic. Instead of the hardcoded NudeNet +
person-segmentation + eye-landmark setup, you list the YOLO models you want
in a **pipeline config**, and the censor config refers to their labels.

The Python API and both config formats changed. This guide covers everything
you need to update, in four steps:

1. [Create a pipeline.yml](#1-create-a-pipelineyml) (replaces `CoreConfig`)
2. [Update the Python code that creates pipelines](#2-create-pipelines)
3. [Update your censor config](#3-update-your-censor-config)
4. [Read results from `detections`](#4-read-results-from-detections)

At the end are the [behaviour changes](#5-behaviour-changes) to be aware of
and a [checklist](#6-checklist).

---

## 1. Create a pipeline.yml

The models a pipeline loads now live in their own file. The censor config
stays separate, so you can switch censor presets per job without reloading
models.

`examples/pipeline.yml` reproduces the 1.x setup exactly. Copy it and adjust
the paths (relative paths are relative to the YAML file):

```yaml
device: cpu                      # cpu | cuda | cuda:N (default for every model)

models:
  - name: nudenet
    path: models/640m.onnx
    resize: rect
    agnostic_nms: true
    nms_iou: 0.75
    max_det: 0
    min_confidence: 0.05

  - name: people
    path: models/yolo/yolo26n-seg.onnx
    resize: stretch
    classes: [person]
    labels: {person: BODY}       # the person outlines are now called BODY
    min_confidence: 0.05

landmarks:
  path: models/pfld.onnx
  run_on:
    FACE_FEMALE: EYES_FEMALE
    FACE_MALE: EYES_MALE
```

### `CoreConfig` field mapping

| 1.x `CoreConfig` field | 2.0 pipeline.yml |
|---|---|
| `nudenet_path` | `path` of the NudeNet model |
| `hd_model` | `path` of the segmentation model |
| `ed_model` | `landmarks.path` |
| `nn_gpu_enabled` + `nn_cuda_device_id` | `device: cuda:N` on the model (or top-level `device` for all) |
| `hd_gpu_enabled` + `hd_cuda_device_id` | `device` on the segmentation model |
| `ed_gpu_enabled` + `ed_cuda_device_id` | `landmarks.device` |
| `nudenet_min_confidence` | `min_confidence` on the NudeNet model |
| `hd_min_confidence` | `min_confidence` on the segmentation model |
| `debug` | removed |

> **Set `min_confidence` explicitly.** It's a score floor applied before
> anything else: detections below it are never kept or cached. When omitted
> it defaults to 0.25 (the Ultralytics default). Keep it at or below the
> lowest `min_probability` in your censor configs.

### What else the pipeline config can do

- **Any YOLO model:** YOLOv8/v11 and end-to-end YOLOv10/YOLO26 exports, in
  detect or segment variants. Class names, input size and layout are read
  from the model.
- **`classes`:** keep only some classes (by name or id).
- **`labels` / `label_prefix`:** rename labels. Every label must be unique
  across all models; a collision is an error at load time.
- **`run_on` + `crop_padding`:** a cascade that runs a model on crops of other
  labels, for example a plate model on `car` crops.
- **`resize`:** `letterbox` (the default), `stretch` or `rect`
  (dynamic-input models only).

---

## 2. Create pipelines

`CoreConfig` and the `ImagePipeline(config, ...)` constructor are gone.

**1.x**

```python
core = cc.CoreConfig()
core.nudenet_path = "models/640m.onnx"
core.hd_model = "models/yolo/yolo26n-seg.onnx"
core.ed_model = "models/pfld.onnx"
core.nn_gpu_enabled = True

pipeline = cc.ImagePipeline(core, max_workers=4, mode="s")
video = cc.VideoPipeline(core, max_workers=4)
```

**2.0**

```python
pipeline = cc.ImagePipeline.from_yaml("pipeline.yml", max_workers=4, mode="s")

# or without a file, with the same structure:
pipeline = cc.ImagePipeline(
    models=[{"name": "people", "path": "models/yolo/yolo26n-seg.onnx",
             "classes": ["person"], "labels": {"person": "BODY"}}],
    device="cuda:0",
    max_workers=4,
)

video = cc.VideoPipeline.from_yaml("pipeline.yml", max_workers=4)  # owns its pipeline
video = cc.VideoPipeline(pipeline)                                  # or wraps an existing one
```

`start()`, `stop()`, `submit()`, `process_batch()`, the context manager and
`wait_any()` are unchanged. Two new properties:

- `pipeline.models`: the stage names, e.g. `["nudenet", "people", "landmarks"]`
- `pipeline.labels`: every label the pipeline can produce, mapped to its model

`mode` still exists:

- `'s'` runs one model at a time. A model only needed for `clip_to` runs only
  when a detection actually needs clipping.
- `'p'` runs independent models in parallel.

---

## 3. Update your censor config

The structure (`features_to_censor`, `default_censor_config`,
`feature_overrides`, styles, overlays, borders, safety margins, inverse,
merging) is unchanged. Only the body-segmentation keys and the sticker overlay changed:

| 1.x | 2.0 |
|---|---|
| `intersect_human: true` | `clip_to: [BODY]` (any segmentation label, or several) |
| `intersect_human: false` | delete it |
| `FULL_BODY` in `features_to_censor` / `feature_overrides` | `BODY` (your segmentation label) |
| `body_conf_threshold: 0.4` | `feature_overrides: {BODY: {min_probability: 0.4}}` |
| `body_seg_override` | delete it (models run when the config needs them) |
| `merge_overlapping_censor_boxes` | delete it (it never did anything in censor_core) |
| — | `shape: mask` uses the segmentation outline (segmentation labels only) |
| overlay `categories: [plants]` | `stickers: [plants]` (folders and/or single images; `categories` still works but warns) |

Removed keys print a warning that says what replaces them. Misspelled keys and
labels warn with a suggestion (`'min_prob' ... did you mean 'min_probability'`).

### Example

**1.x**

```yaml
features_to_censor: [FACE_FEMALE, FULL_BODY]
body_conf_threshold: 0.4
default_censor_config:
  censor_style: {type: blur, strength: 25}
  min_probability: 0.25
  intersect_human: false
feature_overrides:
  FACE_FEMALE:
    censor_style: {type: pixel, factor: 25}
    intersect_human: true
  FULL_BODY:
    censor_style: {type: pixel, factor: 30}
```

**2.0**

```yaml
features_to_censor: [FACE_FEMALE, BODY]
default_censor_config:
  censor_style: {type: blur, strength: 25}
  min_probability: 0.25
feature_overrides:
  FACE_FEMALE:
    censor_style: {type: pixel, factor: 25}
    clip_to: [BODY]
  BODY:
    censor_style: {type: pixel, factor: 30}
    min_probability: 0.4        # was body_conf_threshold
```

### Shapes

`shape` works as before, now for any model:

- **`default`:** the detection's own shape. That's the outline for segmentation
  models and eyes, and the box otherwise. `FULL_BODY` behaved the same way.
- **`mask`:** the outline, and an error if the label comes from a detect
  model.
- **`ellipse`, `circle`, `rectangle`:** fitted to the outline (or the box).

### Thresholds of `clip_to` targets

A `clip_to` target such as `BODY` uses its own `min_probability`. That comes
from `feature_overrides.BODY` when set, even if `BODY` itself isn't censored,
and otherwise from `default_censor_config`. Before, `body_conf_threshold`
(default 0.5) decided this.

---

## 4. Read results from `detections`

`Job.result` no longer has `features`, `bodies` and `eyes`. Every detection is
in one list, in pipeline order:

```python
{
    "image": ndarray,            # censored image (the input image for detection-only jobs)
    "output_path": str | None,
    "detections": [
        {
            "id": 0,             # position in this list
            "label": "FACE_FEMALE",
            "score": 0.83,
            "box": (x, y, w, h),
            "polygons": [],      # outline parts for segmentation models and eyes, largest first
            "model": "nudenet",  # stage that produced it
            "parent": None,      # id of the detection it was found in (cascades, eyes)
        },
        ...
    ],
    "cached_models": ["nudenet"],  # stages whose results came from the cache
}
```

To rebuild the old lists while migrating:

| 1.x | 2.0 |
|---|---|
| `result["features"]` | `[d for d in result["detections"] if d["model"] == "nudenet"]` |
| `result["bodies"]` | `[d for d in result["detections"] if d["label"] == "BODY"]` |
| body `["shape"]` | `d["polygons"][0]` (the largest part; bodies can now have several) |
| `result["eyes"]` | `[d for d in result["detections"] if d["model"] == "landmarks"]` |
| eye `["shape"]` | `d["polygons"][0]` |

An eye's `parent` is the id of the face it was found in.

### Detection-only jobs

A job **without** a censor config runs every model and returns the detections
uncensored:

```python
job = pipeline.submit(cc.Job(image=img)).wait()  # all models, no censoring
```

With a config, only the models that config needs run, and `early_exit=True`
returns their detections without censoring.

A `VideoJob` now needs a censor config unless `early_exit=True`.

---

## 5. Behaviour changes

Most changes fix 1.x behaviour; censoring output for equivalent configs is
otherwise the same.

- **Clipping only where asked.** 1.x clipped *every* censored feature (and
  eyes) to the body outlines whenever body segmentation had run, even without
  `intersect_human`. Now only labels with `clip_to` are clipped.
- **Failed video frames fail the job.** 1.x silently left a frame uncensored
  when its detection failed.
- **Better NudeNet input on wide/tall images.** `rect` now pads to a multiple
  of 32 instead of stretching. Output matches Ultralytics exactly, and some
  faces that 1.x missed are now found.
- **Smoother segmentation outlines.** They're upsampled like Ultralytics, not
  blocky, and detached parts (e.g. a hand) are kept.
- **Bugs fixed in 1.x paths:**
  - non-person COCO objects (bus, tie) counted as bodies
  - eye bars appeared on junk face candidates
  - safety margins scaled with box position
  - `FULL_BODY` censored nothing in sequential mode
  - misspelled keys were silently ignored
- **Caches are rebuilt.** The cache format changed. Old cache files are
  ignored and overwritten. Cache entries are now per model, so changing one
  model's settings only reruns that model.
- **Unknown labels.** A censored label that no model produces now warns once
  and is skipped. `clip_to` an unknown label, or `shape: mask` on a detect
  model, fails the job.

---

## 6. Checklist

- [ ] Create `pipeline.yml` from `examples/pipeline.yml`, with your model
      paths and devices.
- [ ] Replace `CoreConfig` + `ImagePipeline(core, ...)` with
      `ImagePipeline.from_yaml(...)`; same for `VideoPipeline`.
- [ ] In censor configs: `FULL_BODY` → `BODY`, `intersect_human: true` →
      `clip_to: [BODY]`, `body_conf_threshold` → `BODY.min_probability`.
      Remove `intersect_human: false`, `body_seg_override` and
      `merge_overlapping_censor_boxes`.
- [ ] Fix the keys the new warnings point out (e.g. `min_prob`,
      `blur_strength`).
- [ ] Replace `result["features"|"bodies"|"eyes"]` with `result["detections"]`.
      Body and eye `shape` → `polygons`.
- [ ] Give every `VideoJob` a config, or set `early_exit=True`.
- [ ] Run once and check stderr for config warnings.
