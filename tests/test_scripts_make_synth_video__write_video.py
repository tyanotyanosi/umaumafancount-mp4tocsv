"""Tests for ``scripts.make_synth_video.write_video``.

Specification: docs/00-Architecture/scripts_make_synth_video__write_video.yaml

``write_video`` writes synthetic frames ``n_frames`` times into an
MP4 (mp4v, FPS, FRAME_W x FRAME_H) and returns the path:

- ``path = Path(path)``; ``path.parent.mkdir(parents=True, exist_ok=True)``
- if ``frame is None``: ``frame = build_frame()``
- ``writer = cv2.VideoWriter(str(path), fourcc("mp4v"), FPS,
  (FRAME_W, FRAME_H))``
- if not ``writer.isOpened()``: raise
  ``RuntimeError("VideoWriter を開けません: <path>")``
- ``try``: ``writer.write(frame)`` n_frames times; ``finally``:
  ``writer.release()``
- if not ``path.exists()`` or size == 0: raise
  ``RuntimeError("MP4 を書き出せません: <path>")``
- return ``path``

Mocked / stand-in dependencies (per the test-generation rules):
- ``cv2.VideoWriter`` is patched with a ``_FakeWriter`` stand-in
  (isOpened / write / release scripted, calls recorded) for the
  failure and bookkeeping cases; the real writer is used for the two
  real-file cases
- ``scripts.make_synth_video.build_frame`` is patched with a sentinel
  returner for the ``frame=None`` case
- temporary directories are created inside the workspace root (cv2
  cannot open non-ASCII temp paths on this machine) and removed in
  ``finally``

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: VideoWriter を開けない（コーデック・環境）
  behavior: RuntimeError("VideoWriter を開けません: <path>")。release は呼ばれない。
- condition: 出力ファイルが存在しない、またはサイズ 0
  behavior: RuntimeError("MP4 を書き出せません: <path>")。
- condition: 書き込み中に例外
  behavior: release() 実行後に例外が伝播する（finally）。
"""

import shutil
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import scripts.make_synth_video as m
from scripts.make_synth_video import write_video


class _FakeWriter:
    """Stand-in cv2.VideoWriter with scripted isOpened / write behavior."""

    def __init__(self, opened=True, raises=None):
        self.opened = opened
        self.raises = raises
        self.writes = []
        self.released = 0

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.writes.append(frame)
        if self.raises is not None:
            raise self.raises

    def release(self):
        self.released += 1


def _tmp_dir():
    """Create a temporary directory inside the workspace root."""
    return Path(tempfile.mkdtemp(dir=Path(__file__).resolve().parent.parent))


def _white_frame():
    return np.full((m.FRAME_H, m.FRAME_W, 3), 255, dtype=np.uint8)


def test_edge_01():
    """
    input: 'write_video(tmp/"v.mp4", n_frames=2, frame=白 2560x1440 配列)（実 cv2）'
    expected: '返り値は Path(tmp/"v.mp4") と等値。ファイルは存在しサイズ > 0。'
    """
    tmp = _tmp_dir()
    try:
        out_path = tmp / "v.mp4"
        result = write_video(out_path, 2, _white_frame())
        assert result == out_path
        assert out_path.exists()
        assert out_path.stat().st_size > 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_02():
    """
    input: 'frame=None（build_frame を sentinel 返す mock、VideoWriter mock）'
    expected: 'build_frame() が 1 回呼ばれ、その返り値が writer.write に渡される。'
    """
    tmp = _tmp_dir()
    try:
        out_path = tmp / "v.mp4"
        out_path.write_bytes(b"MP4STUB")
        sentinel = _white_frame()
        writer = _FakeWriter()
        with mock.patch("scripts.make_synth_video.build_frame",
                        return_value=sentinel) as bf, \
             mock.patch.object(m.cv2, "VideoWriter", return_value=writer):
            write_video(out_path, 1, None)
        assert bf.call_count == 1
        assert writer.writes == [sentinel]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_03():
    """
    input: 'writer.isOpened() が False を返す（mock）'
    expected: 'RuntimeError。メッセージに "VideoWriter を開けません" を含む。release は呼ばれない。'
    """
    tmp = _tmp_dir()
    try:
        writer = _FakeWriter(opened=False)
        with mock.patch.object(m.cv2, "VideoWriter", return_value=writer):
            with pytest.raises(RuntimeError) as excinfo:
                write_video(tmp / "v.mp4", 1, _white_frame())
        assert "VideoWriter を開けません" in str(excinfo.value)
        assert writer.released == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_04():
    """
    input: 'writer は開けるがファイルが作られない（mock writer、空の tmp 内パス）'
    expected: 'RuntimeError。メッセージに "MP4 を書き出せません" を含む。'
    """
    tmp = _tmp_dir()
    try:
        writer = _FakeWriter(opened=True)
        with mock.patch.object(m.cv2, "VideoWriter", return_value=writer):
            with pytest.raises(RuntimeError) as excinfo:
                write_video(tmp / "v.mp4", 2, _white_frame())
        assert "MP4 を書き出せません" in str(excinfo.value)
        assert writer.released == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_05():
    """
    input: 'path に str を渡す（VideoWriter mock）'
    expected: '返り値は Path インスタンスで Path(入力 str) と等値。'
    """
    tmp = _tmp_dir()
    try:
        out_path = tmp / "v.mp4"
        out_path.write_bytes(b"MP4STUB")
        writer = _FakeWriter()
        with mock.patch.object(m.cv2, "VideoWriter", return_value=writer):
            result = write_video(str(out_path), 1, _white_frame())
        assert isinstance(result, Path)
        assert result == out_path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_06():
    """
    input: '親ディレクトリが未作成（実 writer、tmp/"a/b/v.mp4"）'
    expected: '親ディレクトリが自動作成され、書き出しに成功する。'
    """
    tmp = _tmp_dir()
    try:
        out_path = tmp / "a" / "b" / "v.mp4"
        result = write_video(out_path, 1, _white_frame())
        assert result == out_path
        assert out_path.parent.is_dir()
        assert out_path.exists() and out_path.stat().st_size > 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_07():
    """
    input: 'writer.write が例外を送出する（mock）'
    expected: '例外が伝播し、かつ writer.release() が呼ばれている（finally）。'
    """
    tmp = _tmp_dir()
    try:
        boom = RuntimeError("writeboom")
        writer = _FakeWriter(opened=True, raises=boom)
        with mock.patch.object(m.cv2, "VideoWriter", return_value=writer):
            with pytest.raises(RuntimeError) as excinfo:
                write_video(tmp / "v.mp4", 3, _white_frame())
        assert excinfo.value is boom
        assert writer.released == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
