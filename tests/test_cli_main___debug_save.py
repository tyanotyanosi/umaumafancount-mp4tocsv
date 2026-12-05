"""Tests for ``cli.main._debug_save``.

Specification: docs/00-Architecture/cli_main___debug_save.yaml

``_debug_save`` saves debug artifacts under ``debug_dir``:

- if ``image`` is not None, ``cv2.imwrite(str(debug_dir / f"{stem}.png"),
  image)`` writes the image
- if ``text`` is not None, ``debug_dir / f"{stem}.txt"`` is written with
  ``text`` as-is (UTF-8); an empty string produces an empty file
- if both are None, nothing is written

No mocked / stand-in dependencies: ``debug_dir`` is a real temporary
directory under the session workspace (the platform temp area is not
writable for subdirectory creation under the file sandbox; the workspace
is), ``image`` is a real small numpy BGR array, and ``cv2.imwrite`` /
``open(...)`` run real.

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "debug_dir が存在しない、または書き込み権限がない"
  behavior: "open(...) は FileNotFoundError / PermissionError 等を送出する。いずれも本関数では捕捉せず呼び出し側へ伝播する"
- condition: "image が cv2.imwrite に適さない型"
  behavior: "cv2.error 等が本関数で捕捉されず呼び出し側へ伝播する"
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from cli.main import _debug_save


def _tmp_dir():
    """Create a temporary directory under the session workspace."""
    workspace = Path(__file__).resolve().parent.parent
    return Path(tempfile.mkdtemp(dir=workspace))


def _image():
    """Create a real small BGR numpy image."""
    return np.zeros((10, 20, 3), dtype=np.uint8)


def test_edge_01():
    """
    input: image のみ指定（text=None）
    expected: {stem}.png のみ書き出され、.txt は作られない
    """
    tmp = _tmp_dir()
    try:
        _debug_save(tmp, "frame_0000", image=_image())
        assert (tmp / "frame_0000.png").is_file()
        assert not (tmp / "frame_0000.txt").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_02():
    """
    input: text のみ指定（image=None、text="123"）
    expected: {stem}.txt のみ作られ、内容は "123"; .png は作られない
    """
    tmp = _tmp_dir()
    try:
        _debug_save(tmp, "frame_0000_card0_fan_ocr", text="123")
        assert not (tmp / "frame_0000_card0_fan_ocr.png").exists()
        assert (tmp / "frame_0000_card0_fan_ocr.txt").read_text(
            encoding="utf-8") == "123"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_03():
    """
    input: text=""（空文字列）
    expected: {stem}.txt が空ファイルとして作られる（None と違い書き出し対象になる）
    """
    tmp = _tmp_dir()
    try:
        _debug_save(tmp, "empty_ocr", text="")
        p = tmp / "empty_ocr.txt"
        assert p.is_file()
        assert p.read_text(encoding="utf-8") == ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_04():
    """
    input: image=None かつ text=None
    expected: 何も書き出されない（no-op）
    """
    tmp = _tmp_dir()
    try:
        _debug_save(tmp, "noop")
        assert list(tmp.iterdir()) == []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_05():
    """
    input: image と text 両方指定
    expected: .png と .txt の両方が書き出される
    """
    tmp = _tmp_dir()
    try:
        _debug_save(tmp, "both", image=_image(), text="t")
        assert (tmp / "both.png").is_file()
        assert (tmp / "both.txt").read_text(encoding="utf-8") == "t"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)