# Changelog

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
