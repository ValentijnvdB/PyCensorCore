# Changelog

## 2.4.0

- Overlapping censor areas with the same style and options are censored once, as one area (their union),
  instead of the overlap being censored a second time over the first result. The merged area takes its other
  fields from the highest-scoring box and is drawn where its first box would be. This changes the output where
  same-style areas overlap.
- `merge_overlapping_areas: {<style>: true/false}` turns this off per style: a built-in type or
  `"custom, <name>"` (only for a folder in `custom_styles_dir`). Styles not listed are merged. Unknown or
  uninstalled styles and non-boolean values give a warning and are ignored.
- Boxes with the same priority are drawn in the order they were found (stable sort).

## 2.3.0

- Custom censor styles: `censor_style: {type: custom, name: <name>, plugin_path: <file>, ...options}`
  (or `type: "custom, <name>"`) censors with a plugin, a shared library with the plain-C interface of
  `censor_style_plugin.h` (`cs_censor`, optional `cs_validate`, `cs_inverse`, `cs_priority`). The other keys
  are the plugin's options. A custom style can also be the `inverse_censor_style` when it has `cs_inverse`.
  A missing or unusable plugin, or options it rejects, make the config invalid; a failing `cs_censor` fails
  the job. Plugins are loaded once per path and never unloaded. Linux and macOS only.
- `custom_styles_dir` is a known top-level key (the folder an application builds custom styles from; censor_core
  itself only uses `plugin_path`), so it no longer warns.
- `censor_core.plugin_include_dir()` (the folder with `censor_style_plugin.h`, shipped in the wheel) and
  `censor_core.plugin_abi_version()`.

## 2.2.1

- The `Frames done: n/total` log line of video detection counts against the frames it detects
  (sampled at `censor_fps`, not cached) instead of every frame of the video, so it ends at the
  total instead of part-way, and is printed every 5% of them.

## 2.2.0

- Video caches are named after the video's contents (`<hash>.video.bin`) instead of its file name.
  The same video under another name or in another folder now finds its cache, and two different
  videos with the same name no longer share one. Caches written by earlier versions are not used
  (they can be deleted).
- A video job that is cancelled or fails while detecting saves the frames it already detected to the
  cache, so the next job for that video continues from there.
- Cache files are written atomically (a temporary file, then a rename), so a reader never sees a
  half-written file.

## 2.1.1

- `JobHandle.done()` no longer raises `std::future_error: No associated state` after `wait()`, and
  `wait()` can be called more than once.

## 2.1.0

- `VideoJob` progress: read-only `phase` (`None`, `'detecting'`, `'censoring'`, `'encoding'`, `'done'`),
  `frames_done` and `frames_total`, updated while `VideoPipeline.submit()` runs and safe to read from
  another thread. `phase` is `'done'` after every finish, also after an error or a cancel.
- `VideoJob.cancel()` and `VideoJob.cancelled`: stop a job from any thread, also while it runs. A
  cancelled job ends with `success=False`, `error == "cancelled"` and no output file or temporary AVI.
- `ImagePipeline.graph.stage(model_name).polygons`: whether a model segments. `KeyError` for an unknown
  model.
- `VideoPipeline.submit(job)` now fills in the `VideoJob` you pass and returns that same object (it used
  to return a copy). Code that uses the return value works as before.

## 2.0.0

Model-agnostic rewrite; see [MIGRATION.md](MIGRATION.md).
