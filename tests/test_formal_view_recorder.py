"""The evidence writer owns its pixels and cannot hide a failed write."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from vericap_libero40_trial import _ViewRecorder


def test_view_copies_recycled_buffers_and_drains_on_close(tmp_path):
    rgb = np.zeros((8, 9, 3), dtype=np.uint8)
    camera = SimpleNamespace(rgb=rgb, depth_m=np.zeros((8, 9)), intrinsics=np.eye(3))
    pose = np.eye(4)
    recorder = _ViewRecorder()
    try:
        for i in range(5):
            rgb.fill(i)
            camera.depth_m.fill(i)
            camera.intrinsics[0, 0] = pose[1, 3] = i
            recorder.record(tmp_path / str(i), camera, pose)
            assert len(recorder.pending) <= 2
            if i == 2:
                recorder.check(flush=True)
                assert (tmp_path / "2.npz").is_file() and not recorder.pending
    finally:
        recorder.close()
    for i in range(5):
        with Image.open(tmp_path / f"{i}.png") as pic, np.load(tmp_path / f"{i}.npz") as arrays:
            assert np.all(np.asarray(pic) == i) and np.all(arrays["depth"] == i)
            assert arrays["K"][0, 0] == arrays["T"][1, 3] == i


def test_no_submission_or_completion_when_view_write_failed(tmp_path):
    a = np.zeros((1, 1), dtype=np.uint8)
    camera = SimpleNamespace(rgb=a, depth_m=a, intrinsics=np.eye(3))
    recorder = _ViewRecorder()
    recorder.record(tmp_path / "missing" / "view", camera, np.eye(4))
    with pytest.raises(FileNotFoundError):
        recorder.check(flush=True)
    with pytest.raises(FileNotFoundError):
        recorder.close()
