"""Video pipeline smoke test (requires ffmpeg/ffprobe on PATH)."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

import cv2
import pytest

from scenarios import SCENARIOS

N_FRAMES = 30
FPS = 15


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed"
)


def _make_clip(images_dir, path) -> None:
    frame = cv2.imread(str(images_dir / "zidane.jpg"))
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for _ in range(N_FRAMES):
        writer.write(frame)
    writer.release()


@needs_ffmpeg
def test_video_roundtrip(cc, pipelines, images_dir, tmp_path) -> None:
    # Shell metacharacters in the file names must be passed to ffmpeg literally.
    weird = tmp_path / "it's a $HOME `x` dir"
    weird.mkdir()
    src = weird / "in put.mp4"
    _make_clip(images_dir, src)

    out = weird / "out put.mp4"
    _, config = SCENARIOS["faces_bar"]
    vp = cc.VideoPipeline(pipelines["s"])
    job = vp.submit(cc.VideoJob(str(src), str(out), config=config, censor_fps=FPS, use_cache=False))

    assert job.success, job.error
    assert out.is_file()
    cap = cv2.VideoCapture(str(out))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(count - N_FRAMES) <= 1, count


@needs_ffmpeg
def test_video_ffmpeg_failure_is_reported(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    out = tmp_path / "missing_dir" / "out.mp4"  # ffmpeg cannot write here

    _, config = SCENARIOS["faces_bar"]
    vp = cc.VideoPipeline(pipelines["s"])
    job = vp.submit(cc.VideoJob(str(src), str(out), config=config, censor_fps=FPS, use_cache=False))

    assert not job.success
    assert "ffmpeg failed" in (job.error or "")
    assert not any(p.suffix == ".avi" for p in tmp_path.rglob("*")), "temporary AVI left behind"


@needs_ffmpeg
def test_video_cache_roundtrip(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    cache = tmp_path / "cache"
    vp = cc.VideoPipeline(pipelines["s"])

    _, faces = SCENARIOS["faces_bar"]
    for i in range(2):  # second run reads the cache
        out = tmp_path / f"out{i}.mp4"
        job = vp.submit(cc.VideoJob(str(src), str(out), config=faces, censor_fps=FPS, cache_base_dir=str(cache)))
        assert job.success, job.error
        assert out.is_file()
    assert any(cache.rglob("*"))

    # A config needing another model fills in the missing stage on the cached frames.
    _, body = SCENARIOS["full_body"]
    job = vp.submit(cc.VideoJob(str(src), str(tmp_path / "body.mp4"), config=body, censor_fps=FPS,
                                cache_base_dir=str(cache)))
    assert job.success, job.error


def _detecting_totals(samples) -> list[int]:
    """The frames_total of every detecting sample: how many frames a job had to detect."""
    return [total for phase, _, total in samples if phase == "detecting"]


@needs_ffmpeg
def test_video_cache_is_found_by_content(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "a" / "in.mp4"
    src.parent.mkdir()
    _make_clip(images_dir, src)
    cache = tmp_path / "cache"
    vp = cc.VideoPipeline(pipelines["s"])
    _, config = SCENARIOS["faces_bar"]
    job = vp.submit(cc.VideoJob(str(src), str(tmp_path / "out0.mp4"), config=config, censor_fps=FPS,
                                cache_base_dir=str(cache)))
    assert job.success, job.error
    assert len(list(cache.iterdir())) == 1

    # The same video under another name, in another folder: every frame comes from the cache.
    copy = tmp_path / "b" / "other name.mp4"
    copy.parent.mkdir()
    copy.write_bytes(src.read_bytes())
    job = cc.VideoJob(str(copy), str(tmp_path / "out1.mp4"), config=config, censor_fps=FPS, cache_base_dir=str(cache))
    samples = _submit_watched(vp, job).samples
    assert job.success, job.error
    assert all(total == 0 for total in _detecting_totals(samples)), "detected frames again"
    assert len(list(cache.iterdir())) == 1

    # Another video with the same name gets its own cache.
    other = tmp_path / "c" / "in.mp4"
    other.parent.mkdir()
    frame = cv2.imread(str(images_dir / "bus.jpg"))
    writer = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (frame.shape[1], frame.shape[0]))
    for _ in range(5):
        writer.write(frame)
    writer.release()
    job = vp.submit(cc.VideoJob(str(other), str(tmp_path / "out2.mp4"), config=config, censor_fps=FPS,
                                cache_base_dir=str(cache)))
    assert job.success, job.error
    assert len(list(cache.iterdir())) == 2


@needs_ffmpeg
def test_video_cancelled_while_detecting_keeps_its_detections(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    cache = tmp_path / "cache"
    vp = cc.VideoPipeline(pipelines["s"])
    _, config = SCENARIOS["faces_bar"]

    job = cc.VideoJob(str(src), str(tmp_path / "out.mp4"), config=config, censor_fps=FPS, cache_base_dir=str(cache))
    watcher = _submit_watched(vp, job, cancel_during="detecting")
    assert watcher.cancelled_at is not None, "never saw the job detecting"
    assert job.error == "cancelled"
    _, detected, full = watcher.cancelled_at
    assert any(cache.iterdir()), "the detections were not saved"

    # The next job only detects the frames that were still missing.
    job = cc.VideoJob(str(src), str(tmp_path / "out.mp4"), config=config, censor_fps=FPS, cache_base_dir=str(cache))
    samples = _submit_watched(vp, job).samples
    assert job.success, job.error
    assert max(_detecting_totals(samples), default=0) <= full - detected, samples


@needs_ffmpeg
def test_video_without_config_needs_early_exit(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    vp = cc.VideoPipeline(pipelines["s"])
    job = vp.submit(cc.VideoJob(str(src), str(tmp_path / "out.mp4"), censor_fps=FPS, use_cache=False))
    assert not job.success and "censor config" in job.error
    job = vp.submit(cc.VideoJob(str(src), str(tmp_path / "out.mp4"), censor_fps=FPS, use_cache=False, early_exit=True))
    assert job.success, job.error


def _probe(path) -> tuple[str, str, int, int]:
    """(video codec, audio codec, width, height) of a file."""
    def entry(stream: str, field: str) -> str:
        return subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", f"stream={field}",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
    return entry("v:0", "codec_name"), entry("a:0", "codec_name"), int(entry("v:0", "width")), int(entry("v:0", "height"))


def _make_clip_with_audio(images_dir, path, size=(321, 241)) -> None:
    """An odd-sized clip with a sine-wave audio track, in the container given by the extension."""
    still = path.with_name("still.png")
    cv2.imwrite(str(still), cv2.resize(cv2.imread(str(images_dir / "zidane.jpg")), size))
    # yuv444p: H.264 in 4:2:0 can't hold an odd frame size; VP9 can.
    codecs = ["-c:v", "libvpx-vp9", "-c:a", "libopus"] if path.suffix.lower() == ".webm" else \
             ["-c:v", "libx264", "-pix_fmt", "yuv444p", "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(still),
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={N_FRAMES / FPS}",
                    *codecs, "-frames:v", str(N_FRAMES), "-shortest", str(path)], check=True)
    still.unlink()


# Expected (video, audio) codec per output format, by source container.
_EXPECTED = {
    ".mp4":  {"mp4": ("h264", "aac"),  "webm": ("h264", "aac")},
    ".m4v":  {"mp4": ("h264", "aac"),  "webm": ("h264", "aac")},
    ".mov":  {"mp4": ("h264", "aac"),  "webm": ("h264", "aac")},
    ".mkv":  {"mp4": ("h264", "aac"),  "webm": ("h264", "opus")},  # mkv copies the audio
    ".webm": {"mp4": ("vp9",  "opus"), "webm": ("vp9",  "opus")},
    ".avi":  {"mp4": ("h264", "mp3"),  "webm": ("h264", "mp3")},
}


@needs_ffmpeg
@pytest.mark.parametrize("source", ["mp4", "WEBM"])  # upper case: input extensions keep the user's spelling
def test_video_output_formats(cc, pipelines, images_dir, tmp_path, source) -> None:
    src = tmp_path / f"in.{source}"
    _make_clip_with_audio(images_dir, src)

    _, config = SCENARIOS["faces_bar"]
    vp = cc.VideoPipeline(pipelines["s"])
    for ext, expected in _EXPECTED.items():
        out = tmp_path / f"out{ext}"
        job = vp.submit(cc.VideoJob(str(src), str(out), config=config, censor_fps=FPS, use_cache=False))
        assert job.success, f"{ext}: {job.error}"
        vcodec, acodec, w, h = _probe(out)
        decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"],
                                capture_output=True, text=True)
        assert decode.returncode == 0 and not decode.stderr, f"{ext}: {decode.stderr}"  # plays cleanly
        assert (vcodec, acodec) == expected[source.lower()], ext
        assert (w, h) == (322, 242), ext  # the odd 321x241 source is padded to even


@needs_ffmpeg
def test_video_gif_from_mp4(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip_with_audio(images_dir, src)
    out = tmp_path / "out.gif"
    _, config = SCENARIOS["faces_bar"]
    job = cc.VideoPipeline(pipelines["s"]).submit(
        cc.VideoJob(str(src), str(out), config=config, censor_fps=FPS, use_cache=False))
    assert job.success, job.error
    vcodec, acodec, _, _ = _probe(out)
    assert (vcodec, acodec) == ("gif", "")


# ------------------------------------------------------------------ progress and cancel

PHASES = ["detecting", "censoring", "encoding", "done"]


class _Watcher(threading.Thread):
    """Samples (phase, frames_done, frames_total) of a job while submit() runs in this thread's sibling."""

    def __init__(self, job, cancel_during=None):
        super().__init__(daemon=True)
        self.job, self.cancel_during = job, cancel_during
        self.samples: list[tuple] = []
        self.cancelled_at: tuple | None = None
        self.cancel_time: float | None = None
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            sample = (self.job.phase, self.job.frames_done, self.job.frames_total)
            self.samples.append(sample)
            if self.cancel_during and self.cancelled_at is None and sample[0] == self.cancel_during \
                    and sample[1] >= 1:
                self.job.cancel()
                self.cancelled_at, self.cancel_time = sample, time.monotonic()
            time.sleep(0.0005)


def _submit_watched(vp, job, cancel_during=None) -> _Watcher:
    watcher = _Watcher(job, cancel_during)
    watcher.start()
    try:
        vp.submit(job)
    finally:
        watcher.stop.set()
        watcher.join()
    return watcher


@needs_ffmpeg
def test_video_progress_ends_done(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    _, config = SCENARIOS["faces_bar"]
    job = cc.VideoJob(str(src), str(tmp_path / "out.mp4"), config=config, censor_fps=FPS, use_cache=False)
    assert job.phase is None and not job.cancelled
    assert (job.frames_done, job.frames_total) == (0, 0)

    samples = _submit_watched(cc.VideoPipeline(pipelines["s"]), job).samples

    assert job.success, job.error
    assert job.phase == "done"

    # Phases appear in order, and the counts never go down within a phase.
    seen = [s for s in samples if s[0] is not None]
    order = [PHASES.index(s[0]) for s in seen]
    assert order == sorted(order), f"phases out of order: {[s[0] for s in seen]}"
    assert "censoring" in {s[0] for s in seen}
    for phase in PHASES:
        done = [d for p, d, _ in seen if p == phase]
        assert done == sorted(done), f"frames_done went down while {phase}"
    for phase, done, total in seen:
        if phase == "detecting":
            assert total == N_FRAMES and 0 <= done <= total  # no cache: every analysed frame
        elif phase == "censoring":
            assert total == N_FRAMES and 0 <= done <= total
        elif phase == "encoding":
            assert total == 0


@needs_ffmpeg
def test_video_cancel_before_start(cc, pipelines, images_dir, tmp_path) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    _, config = SCENARIOS["faces_bar"]
    job = cc.VideoJob(str(src), str(tmp_path / "out.mp4"), config=config, use_cache=False)
    job.cancel()
    assert job.cancelled

    cc.VideoPipeline(pipelines["s"]).submit(job)
    assert not job.success and job.error == "cancelled" and job.phase == "done"
    assert not (tmp_path / "out.mp4").exists()


@needs_ffmpeg
@pytest.mark.parametrize("during", ["detecting", "censoring"])
def test_video_cancel_while_running(cc, pipelines, images_dir, tmp_path, during) -> None:
    src = tmp_path / "in.mp4"
    _make_clip(images_dir, src)
    _, config = SCENARIOS["faces_bar"]
    job = cc.VideoJob(str(src), str(tmp_path / "out.mp4"), config=config, censor_fps=FPS, use_cache=False)

    watcher = _submit_watched(cc.VideoPipeline(pipelines["s"]), job, cancel_during=during)
    stopped = time.monotonic()

    assert watcher.cancelled_at is not None, f"never saw phase {during!r}: {watcher.samples[-1:]}"
    assert not job.success and job.error == "cancelled"
    assert job.phase == "done"
    assert stopped - watcher.cancel_time < 0.5, "took too long to stop after cancel()"
    assert not (tmp_path / "out.mp4").exists()
    assert not any(p.suffix == ".avi" for p in tmp_path.rglob("*")), "temporary AVI left behind"
