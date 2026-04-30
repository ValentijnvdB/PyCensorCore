"""
Type stubs for censor_core — C++ Image Censoring Pipeline.

These stubs are auto-generated from censor_core.cpp and provide IDE
auto-completion and static type checking (mypy / pyright / PyCharm).
"""

from __future__ import annotations

from typing import Any, Optional
import numpy as np

# ── TypedDicts for return values ───────────────────────────────────────────────
# The C++ side returns plain dicts; these aliases document their shape.

class DetectionDict:
    """Shape of a single detection returned in Job.result["features"]."""
    label: str
    score: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    timestamp: float

class BodyDict:
    """Shape of a single body detection returned in Job.result["bodies"]."""
    shape: list[tuple[float, float]]  # polygon contour points
    score: float

class ProcessedResultDict:
    """Shape of Job.result once a job has completed successfully."""
    image: np.ndarray                      # HxWx3 uint8 BGR
    output_path: str | None
    features: list[dict[str, Any]]         # list of DetectionDict-shaped dicts
    bodies: list[dict[str, Any]]           # list of BodyDict-shaped dicts

# ── CoreConfig ────────────────────────────────────────────────────────────────

class CoreConfig:
    """
    Runtime configuration for the inference pipeline (GPU devices, model
    paths, confidence thresholds, etc.).  Passed to
    :meth:`AppConfig.initialize`.
    """

    nn_gpu_enabled: bool
    nn_cuda_device_id: int
    hd_gpu_enabled: bool
    hd_cuda_device_id: int
    debug: bool
    body_detection_model: str
    nudenet_min_confidence: float
    body_detection_min_confidence: float

    def __init__(self) -> None: ...

# ── AppConfig ─────────────────────────────────────────────────────────────────

class AppFlags:
    """Opaque flags object returned by :meth:`AppConfig.flags`."""
    ...

class AppConfig:
    """
    Frozen singleton holding global application configuration.
    Call :meth:`initialize` once at startup before creating any pipeline.
    """

    @staticmethod
    def instance() -> AppConfig:
        """Return the process-wide singleton instance."""
        ...

    def initialize(self, config: CoreConfig) -> None:
        """Freeze the configuration.  Must be called exactly once."""
        ...

    def flags(self) -> AppFlags:
        """Return the associated :class:`AppFlags` object."""
        ...

# ── CensorConfig (opaque) ──────────────────────────────────────────────────────

class CensorConfig:
    """
    Opaque handle to a loaded censor configuration.
    Construct via :func:`load_censor_config` or pass a plain ``dict``
    wherever a config is accepted.
    """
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
        Root directory used for cache look-ups and writes.
    config:
        A plain ``dict`` (converted to ``CensorConfig`` internally) or
        ``None`` to use the default config loaded from
        ``./default_censor_config.yml``.
    size:
        Inference input size (default: 640).
    timestamp:
        Caller-supplied timestamp (e.g. video frame time in seconds).
    early_exit:
        When ``True`` the pipeline skips censoring and returns the image as-is.
    override_cache:
        When ``True`` a cached result is ignored and re-computed.
    skip_existing:
        When ``True`` the job is skipped if the output file already exists.
    use_cache:
        When ``True`` model results are read from and written to cache.
    """

    def __init__(
        self,
        image: np.ndarray | str | None = None,
        job_id: str = "",
        output_path: str | None = None,
        cache_base_dir: str | None = None,
        config: dict[str, Any] | None = None,
        size: int = 640,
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
        ``image``, ``output_path``, ``features``, and ``bodies``.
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
    GPU-accelerated image censoring pipeline backed by a C++ thread pool and
    ONNX Runtime / CUDA inference.

    Parameters
    ----------
    max_workers:
        Number of CPU worker threads in the thread pool (default: 4).
    nn_version:
        NudeNet model version to use — ``2`` for NudeNetV2 (RetinaNet/NHWC)
        or ``3`` for NudeNetV3 (YOLOv8-based, default).
    mode:
        Pipeline mode character (default: ``'s'`` for standard).

    Typical usage::

        with ImagePipeline(max_workers=4) as pipeline:
            handle = pipeline.submit(job)
            finished_job = handle.wait()

    Or manually::

        pipeline = ImagePipeline(max_workers=4)
        pipeline.start()
        try:
            handle = pipeline.submit(job)
            finished_job = handle.wait()
        finally:
            pipeline.stop()
    """

    def __init__(
        self,
        max_workers: int = 4,
        nn_version: int = 3,
        mode: str = "s",
    ) -> None: ...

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

def load_censor_config(path: str) -> CensorConfig:
    """
    Load a censor configuration from *path* (YAML or JSON).

    The returned :class:`CensorConfig` is opaque — pass it as ``job.config``
    via a ``dict`` instead if you need to inspect or modify values.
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
        A plain ``dict`` (converted to ``CensorConfig`` internally) or ``None``
        to use the pipeline default.
    job_id:
        Unique identifier.  Auto-generated (UUID4) when left empty.
    size:
        Inference input size passed to the underlying :class:`ImagePipeline`
        (default: 640).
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
        size: int = 640,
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

# ── VideoPipeline ─────────────────────────────────────────────────────────────

class VideoPipeline:
    """
    Synchronous video censoring pipeline backed by an :class:`ImagePipeline`
    for per-frame detection.

    Two construction modes:

    **Owned pipeline** — ``VideoPipeline`` creates and manages its own
    ``ImagePipeline`` internally::

        with VideoPipeline(max_workers=4) as vp:
            job = vp.submit(VideoJob("input.mp4", "output.mp4", config=cfg))
            if job.success:
                print("Written to", job.result)

    **Borrowed pipeline** — wrap an existing, already-started
    ``ImagePipeline`` (useful when image and video censoring share one pool)::

        with ImagePipeline(max_workers=4) as ip:
            vp = VideoPipeline(ip)
            job = vp.submit(VideoJob("input.mp4", "output.mp4"))
    """

    # ── owned-pipeline constructor ────────────────────────────────────────────
    def __init__(self, max_workers: int = 4) -> None:
        """
        Create a ``VideoPipeline`` that owns its own ``ImagePipeline``.

        Parameters
        ----------
        max_workers:
            Number of CPU worker threads forwarded to the internal
            ``ImagePipeline`` (default: 4).
        """
        ...

    # ── borrowed-pipeline constructor ─────────────────────────────────────────
    # overload resolved by pybind11 at runtime based on argument type
    def __init__(self, pipeline: ImagePipeline) -> None:  # type: ignore[misc]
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
        error occurs).  The GIL is released for the duration of the call so
        other Python threads remain responsive.

        Returns the completed :class:`VideoJob` with ``success``, ``error``,
        and ``result`` populated.
        """
        ...

    def __enter__(self) -> VideoPipeline: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
