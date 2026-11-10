"""
Type stubs for censor_core — C++ Image Censoring Pipeline.

These stubs are auto-generated from censor_core.cpp and provide IDE
auto-completion and static type checking (mypy / pyright / PyCharm).
"""

from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np
import numpy.typing as npt

# ── TypedDicts for return values ───────────────────────────────────────────────
# The C++ side returns plain dicts; these aliases document their shape.

class DetectionDict:
    """A detection returned by YoloModel.detect()."""
    label: str
    score: float
    box: tuple[float, float, float, float]  # x, y, width, height (image pixels)
    polygons: list[list[tuple[int, int]]]  # outline parts (largest first) for segmentation models and eyes; empty otherwise

class PipelineDetectionDict(DetectionDict):
    """A detection in Job.result["detections"]."""
    id: int              # position in the detections list
    model: str           # stage that produced it (model name, or "landmarks")
    parent: int | None   # id of the detection it was found in (cascades, landmarks)

class ProcessedResultDict:
    """Shape of Job.result once a job has completed successfully."""
    image: np.ndarray                      # HxWx3 uint8 BGR (censored unless detection only)
    output_path: str | None
    detections: list[dict[str, Any]]       # PipelineDetectionDict-shaped, in pipeline order
    cached_models: list[str]               # stages whose results came from the cache

# ── YoloModel ─────────────────────────────────────────────────────────────────

class YoloModel:
    """
    A YOLO ONNX model: YOLOv8/11 or end-to-end YOLOv10/26, detect or segment.

    Class names, input size, task and output layout are read from the model;
    the keyword arguments override them.
    """
    def __init__(
        self,
        path: str,
        *,
        gpu: bool = False,
        cuda_device: int = 0,
        resize: Literal["letterbox", "stretch", "rect"] = "letterbox",
        layout: Literal["auto", "v8", "end2end"] = "auto",
        min_confidence: float = 0.25,
        nms_iou: float = 0.7,
        agnostic_nms: bool = False,
        max_det: int = 300,
        mask_threshold: float = 0.5,
        classes: list[int | str] = ...,
        names: list[str] = ...,
        imgsz: int = 0,
        labels: dict[str, str] = ...,
        label_prefix: str = "",
        threads: int = 0,
    ) -> None:
        """threads: ONNX Runtime CPU threads; 0 = every logical core (1 on the GPU)."""
        ...
    def detect(self, image: npt.NDArray[np.uint8], size: int = 0) -> list[DetectionDict]:
        """Runs the model on a BGR image. size sets the input size of dynamic-input models."""
        ...
    @property
    def names(self) -> list[str]:
        """Output label of every class id (after labels / label_prefix)."""
        ...
    @property
    def labels(self) -> list[str]:
        """The labels this model can output (after the classes filter)."""
        ...
    @property
    def task(self) -> Literal["detect", "segment"]: ...
    @property
    def layout(self) -> Literal["v8", "end2end"]: ...
    @property
    def dynamic_input(self) -> bool: ...
    @property
    def input_size(self) -> tuple[int, int]:
        """(width, height): the fixed input size, or the default for dynamic models."""
        ...

# ── Job ───────────────────────────────────────────────────────────────────────

class Job:
    """
    Unit of work submitted to :class:`ImagePipeline`.

    Parameters
    ----------
    image:
        Either a HxWx3 uint8 NumPy array (BGR) **or** a path string/Path to
        an image file on disk.  ``None`` means the image will be loaded later.
    job_id:
        Unique identifier.  Auto-generated (UUID4) when left empty.
    output_path:
        Where the censored image should be written.  ``None`` for in-memory
        only.
    cache_base_dir:
        Directory for the detection cache (created if missing). ``None``
        disables caching.
    config:
        The censor config as a plain ``dict``. Only the models it needs run.
        ``None``: every model runs and the detections are returned without
        censoring.
    size:
        Input size for dynamic-input models. 0 (default): each model's own
        size (`imgsz` in pipeline.yml, else the model metadata, else 640).
    timestamp:
        Caller-supplied timestamp (e.g. video frame time in seconds).
    early_exit:
        When ``True`` the pipeline skips censoring and returns the image as-is.
    override_cache:
        When ``True`` a cached result is ignored and re-computed.
    skip_existing:
        When ``True`` the job is skipped if the output file already exists.
    use_cache:
        When ``True`` (and ``cache_base_dir`` is set) model results are read
        from and written to the cache.
    """

    def __init__(
        self,
        image: np.ndarray | str | None = None,
        job_id: str = "",
        output_path: str | None = None,
        cache_base_dir: str | None = None,
        config: dict[str, Any] | None = None,
        size: int = 0,
        timestamp: float = 0.0,
        early_exit: bool = False,
        override_cache: bool = False,
        skip_existing: bool = False,
        use_cache: bool = True,
    ) -> None: ...

    # ── read/write properties ─────────────────────────────────────────────────

    @property
    def image(self) -> np.ndarray | None:
        """HxWx3 uint8 BGR image array, or ``None`` if not yet loaded."""
        ...
    @image.setter
    def image(self, value: np.ndarray | str | None) -> None: ...

    @property
    def output_path(self) -> str | None: ...
    @output_path.setter
    def output_path(self, value: str | None) -> None: ...

    @property
    def cache_base_dir(self) -> str | None: ...
    @cache_base_dir.setter
    def cache_base_dir(self, value: str | None) -> None: ...

    @property
    def config(self) -> None:
        """Always returns ``None`` — ``CensorConfig`` is opaque on the Python side."""
        ...
    @config.setter
    def config(self, value: dict[str, Any] | None) -> None: ...

    job_id: str
    size: int
    timestamp: float
    early_exit: bool
    override_cache: bool
    skip_existing: bool
    use_cache: bool

    # ── read-only result fields ───────────────────────────────────────────────

    @property
    def success(self) -> bool:
        """``True`` once the pipeline has finished processing without error."""
        ...

    @property
    def skipped(self) -> bool:
        """``True`` if the job was skipped (e.g. output already existed)."""
        ...

    @property
    def error(self) -> str:
        """Error message if ``success`` is ``False``, otherwise empty string."""
        ...

    @property
    def result(self) -> dict[str, Any] | None:
        """
        ``None`` until the job completes.  On success contains a
        :class:`ProcessedResultDict`-shaped dict with keys
        ``image``, ``output_path``, ``detections`` and ``cached_models``.
        """
        ...

    @property
    def cancelled(self) -> bool:
        """``True`` if :meth:`cancel` has been called."""
        ...

    def cancel(self) -> None:
        """Request cancellation.  Sets :attr:`cancelled` to ``True``."""
        ...

# ── JobHandle ─────────────────────────────────────────────────────────────────

class JobHandle:
    """
    Returned by :meth:`ImagePipeline.submit`.  Holds a reference to the
    :class:`Job` and an internal future that resolves when processing is done.
    """

    @property
    def job(self) -> Job:
        """The :class:`Job` associated with this handle."""
        ...

    def wait(self) -> Job:
        """Block (releasing the GIL) until the job completes, then return it."""
        ...

    def done(self) -> bool:
        """Non-blocking check — ``True`` if the job has already finished."""
        ...

# ── ImagePipeline ─────────────────────────────────────────────────────────────

class ImagePipeline:
    """
    Image censoring pipeline: runs the configured YOLO models (and optional
    landmark stage) with ONNX Runtime and applies the censor config.

    Parameters
    ----------
    models:
        The models, as in the ``models:`` list of a pipeline.yml. All models
        are loaded in the constructor; errors raise ``RuntimeError``.
    landmarks:
        Optional landmark (eye) stage, as in ``landmarks:`` of a pipeline.yml.
    device:
        Default device for every model: ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
    threads:
        Default ONNX Runtime CPU threads per model, as ``threads:`` in a
        pipeline.yml: a number, or ``"auto"`` (CPU models split the cores).
    max_workers:
        Number of CPU worker threads in the thread pool (default: 4).
    mode:
        ``'s'``: one model at a time, clip_to-only models only when a detection
        needs clipping. ``'p'``: independent models run in parallel, and
        clip_to-only models always run. ``'s'`` does the least work, which suits
        batches with many jobs in flight; ``'p'`` has the lowest latency per
        image, which suits live streams with one frame in flight.

    Typical usage::

        with ImagePipeline.from_yaml("pipeline.yml", max_workers=4) as pipeline:
            handle = pipeline.submit(job)
            finished_job = handle.wait()

    Or manually::

        pipeline = ImagePipeline(models=[{"path": "models/plates.onnx"}])
        pipeline.start()
        try:
            handle = pipeline.submit(job)
            finished_job = handle.wait()
        finally:
            pipeline.stop()
    """

    def __init__(
        self,
        models: list[dict[str, Any]],
        landmarks: dict[str, Any] | None = None,
        device: str = "cpu",
        max_workers: int = 4,
        mode: str = "s",
        threads: int | Literal["auto"] = "auto",
    ) -> None: ...

    @staticmethod
    def from_yaml(path: str, max_workers: int = 4, mode: str = "s") -> ImagePipeline:
        """Loads a pipeline.yml; relative model paths are relative to the file."""
        ...

    @property
    def models(self) -> list[str]:
        """Stage names in pipeline order (``"landmarks"`` last, if configured)."""
        ...

    @property
    def labels(self) -> dict[str, str]:
        """Every label the pipeline can produce, mapped to the model that produces it."""
        ...

    @property
    def graph(self) -> ModelGraph:
        """The model graph: ``graph.stage(model_name).polygons`` tells which models segment."""
        ...

    def start(self) -> None:
        """Start the worker threads.  Must be called before :meth:`submit`."""
        ...

    def stop(self) -> None:
        """Drain the queue and shut down all worker threads."""
        ...

    @property
    def is_running(self) -> bool:
        """``True`` after :meth:`start` and before :meth:`stop`."""
        ...

    def submit(self, job: Job) -> JobHandle:
        """
        Enqueue *job* for processing and return a :class:`JobHandle` immediately.

        The pipeline must be :meth:`start`-ed before calling this.
        """
        ...

    def process_batch(self, jobs: list[Job]) -> list[Job]:
        """
        Submit all *jobs* concurrently and block until every one has finished.

        Returns the same list with each job's :attr:`~Job.result` populated.
        """
        ...

    def __enter__(self) -> ImagePipeline: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...

# ── Module-level helpers ──────────────────────────────────────────────────────

def load_censor_config(path: str) -> dict[str, Any]:
    """
    Read and validate a censor configuration from *path* (YAML or JSON).

    Returns the configuration as a plain ``dict`` that can be inspected,
    modified and passed as ``Job(config=...)``. Raises ``RuntimeError`` on an
    invalid file; unknown keys are reported as warnings on stderr.
    """
    ...

def wait_any(handles: list[JobHandle]) -> JobHandle:
    """
    Block (releasing the GIL) until **any** handle in *handles* is done,
    then return that handle.

    Useful for streaming results as they complete rather than waiting for the
    whole batch::

        handles = [pipeline.submit(job) for job in jobs]
        while handles:
            done = wait_any(handles)
            handles.remove(done)
            process(done.job)
    """
    ...

# ── ModelGraph ────────────────────────────────────────────────────────────────

class StageInfo:
    """One stage (model) of an :class:`ImagePipeline`."""

    @property
    def name(self) -> str: ...

    @property
    def polygons(self) -> bool:
        """``True`` if the stage outputs polygons (a segmentation model or the landmark stage)."""
        ...

class ModelGraph:
    """Read-only view of the models of an :class:`ImagePipeline` (``ImagePipeline.graph``)."""

    def stage(self, name: str) -> StageInfo:
        """
        The stage of a model name (a value of ``ImagePipeline.labels``).

        Raises ``KeyError`` for an unknown model.
        """
        ...

# ── VideoJob ──────────────────────────────────────────────────────────────────

class VideoJob:
    """
    Unit of work submitted to :class:`VideoPipeline`.

    Parameters
    ----------
    video_path:
        Path to the input video file.
    output_path:
        Destination path for the censored video.
    avi_path:
        Optional explicit path for the intermediate raw AVI written during the
        censor pass.  When ``None`` a sibling ``<stem>_tmp.avi`` is used and
        cleaned up automatically.
    cache_base_dir:
        Root directory for binary frame-cache look-ups and writes.
    config:
        The censor config as a plain ``dict``. Required unless ``early_exit``.
    job_id:
        Unique identifier.  Auto-generated (UUID4) when left empty.
    size:
        Input size for dynamic-input models. 0 (default): each model's own
        size (``imgsz`` in pipeline.yml, else the model metadata, else 640).
    early_exit:
        When ``True`` the pipeline stops after detection (no censoring written).
    override_cache:
        When ``True`` any existing frame cache is ignored and re-computed.
    skip_existing:
        When ``True`` the job is skipped if ``output_path`` already exists.
    use_cache:
        When ``True`` detection results are read from and written to cache.
    """

    def __init__(
        self,
        video_path: str,
        output_path: str,
        avi_path: str | None = None,
        cache_base_dir: str | None = None,
        config: dict[str, Any] | None = None,
        job_id: str = "",
        size: int = 0,
        early_exit: bool = False,
        override_cache: bool = False,
        skip_existing: bool = False,
        use_cache: bool = True,
    ) -> None: ...

    # ── read/write properties ─────────────────────────────────────────────────

    @property
    def video_path(self) -> str: ...
    @video_path.setter
    def video_path(self, value: str) -> None: ...

    @property
    def output_path(self) -> str: ...
    @output_path.setter
    def output_path(self, value: str) -> None: ...

    @property
    def avi_path(self) -> str | None: ...
    @avi_path.setter
    def avi_path(self, value: str | None) -> None: ...

    @property
    def cache_base_dir(self) -> str | None: ...
    @cache_base_dir.setter
    def cache_base_dir(self, value: str | None) -> None: ...

    @property
    def config(self) -> None:
        """Always returns ``None`` — ``CensorConfig`` is opaque on the Python side."""
        ...
    @config.setter
    def config(self, value: dict[str, Any] | None) -> None: ...

    job_id: str
    size: int
    early_exit: bool
    override_cache: bool
    skip_existing: bool
    use_cache: bool

    # ── read-only result fields ───────────────────────────────────────────────

    @property
    def success(self) -> bool:
        """``True`` once the pipeline has finished processing without error."""
        ...

    @property
    def skipped(self) -> bool:
        """``True`` if the job was skipped because ``output_path`` already existed."""
        ...

    @property
    def error(self) -> str | None:
        """Error message on failure, ``None`` on success."""
        ...

    @property
    def result(self) -> str | None:
        """
        ``None`` until the job completes.  On success, the absolute path of the
        written output file (same as ``output_path``).
        """
        ...

    # ── progress and cancel (safe to use from another thread while submit() runs) ──

    @property
    def phase(self) -> Literal["detecting", "censoring", "encoding", "done"] | None:
        """
        ``None`` before the job starts, then ``"detecting"`` (running the models on
        the frames that need it), ``"censoring"`` (drawing the censor on every frame),
        ``"encoding"`` (writing the output file) and ``"done"`` (also after an error
        or a cancel).
        """
        ...

    @property
    def frames_done(self) -> int:
        """Frames finished in the current phase; reset to 0 when a phase starts."""
        ...

    @property
    def frames_total(self) -> int:
        """
        Frames in the current phase: the frames that need detection (analysed at
        ``censor_fps`` and not in the cache), or every frame when censoring. 0 when
        unknown (encoding) or when there is nothing to detect.
        """
        ...

    @property
    def cancelled(self) -> bool:
        """Whether :meth:`cancel` was called."""
        ...

    def cancel(self) -> None:
        """
        Stop the job as soon as possible, also while :meth:`VideoPipeline.submit`
        runs in another thread. Never blocks. The job then ends with
        ``success=False``, ``error == "cancelled"`` and no output file.
        """
        ...

# ── VideoPipeline ─────────────────────────────────────────────────────────────

class VideoPipeline:
    """
    Synchronous video censoring pipeline backed by an :class:`ImagePipeline`
    for per-frame detection.

    Two construction modes:

    **Owned pipeline** — ``VideoPipeline`` creates and manages its own
    ``ImagePipeline`` internally::

        with VideoPipeline.from_yaml("pipeline.yml", max_workers=4) as vp:
            job = vp.submit(VideoJob("input.mp4", "output.mp4", config=cfg))
            if job.success:
                print("Written to", job.result)

    **Borrowed pipeline** — wrap an existing, already-started
    ``ImagePipeline`` (useful when image and video censoring share one pool)::

        with ImagePipeline.from_yaml("pipeline.yml", max_workers=4) as ip:
            vp = VideoPipeline(ip)
            job = vp.submit(VideoJob("input.mp4", "output.mp4"))
    """

    # ── owned pipeline ────────────────────────────────────────────────────────
    @staticmethod
    def from_yaml(
        path: str, max_workers: int = 4, max_concurrent_jobs: int = 128, mode: str = "s"
    ) -> VideoPipeline:
        """
        Create a ``VideoPipeline`` with its own (started) ``ImagePipeline``
        loaded from a pipeline.yml. ``max_concurrent_jobs`` is the maximum
        number of frames in flight at once; ``mode`` is the ImagePipeline's
        ``'s'`` or ``'p'``.
        """
        ...

    # ── borrowed pipeline ─────────────────────────────────────────────────────
    def __init__(self, pipeline: ImagePipeline, max_concurrent_jobs: int = 128) -> None:
        """
        Wrap an already-started :class:`ImagePipeline`.

        The caller retains ownership and must ensure the pipeline outlives
        this ``VideoPipeline``.
        """
        ...

    def submit(self, job: VideoJob) -> VideoJob:
        """
        Process *job* synchronously.

        Blocks until the video is fully censored and written to disk (or an
        error occurs, or ``job.cancel()`` is called).  The GIL is released for
        the duration of the call, so other Python threads can read
        ``job.phase`` / ``frames_done`` / ``frames_total`` or call ``job.cancel()``.

        Fills in *job* itself (``success``, ``error``, ``result``) and returns
        the same object.
        """
        ...

    def __enter__(self) -> VideoPipeline: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
