# Changelog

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
