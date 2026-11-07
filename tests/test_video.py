"""Video pipeline smoke test (requires ffmpeg/ffprobe on PATH)."""
from __future__ import annotations

import shutil

import cv2
import pytest

from scenarios import SCENARIOS

N_FRAMES = 30
FPS = 15


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_video_roundtrip(cc, pipelines, images_dir, tmp_path) -> None:
    frame = cv2.imread(str(images_dir / "zidane.jpg"))
    h, w = frame.shape[:2]
    src = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for _ in range(N_FRAMES):
        writer.write(frame)
    writer.release()

    out = tmp_path / "out.mp4"
    _, config = SCENARIOS["faces_bar"]
    vp = cc.VideoPipeline(pipelines["s"])
    job = vp.submit(cc.VideoJob(str(src), str(out), config=config, censor_fps=FPS, use_cache=False))

    assert job.success, job.error
    assert out.is_file()
    cap = cv2.VideoCapture(str(out))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(count - N_FRAMES) <= 1, count
