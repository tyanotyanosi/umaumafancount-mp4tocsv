"""Tests for ``scripts.make_synth_video._load_bgr``.

Specification: docs/00-Architecture/scripts_make_synth_video___load_bgr.yaml

``_load_bgr`` reads a template image under ``TEMPLATE_DIR`` as BGR
(``cv2.IMREAD_COLOR``) and raises ``FileNotFoundError`` when the read
fails:

- ``img = cv2.imread(str(TEMPLATE_DIR / name), cv2.IMREAD_COLOR)``
- if ``img is None``: raise
  ``FileNotFoundError("テンプレートが見つかりません: <TEMPLATE_DIR/name>")``
- otherwise return ``img``

Mocked / stand-in dependencies (per the test-generation rules):
- ``cv2.imread`` is patched with a scripted result for the mock-based
  cases (no real decoding); the git-managed ``template/header_member.png``
  is read for real in the happy-path case

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: cv2.imread が None を返す（ファイル不在・デコード不能）
  behavior: FileNotFoundError("テンプレートが見つかりません: <path>")。
"""

import cv2
import numpy as np
import pytest
from unittest import mock

import scripts.make_synth_video as m
from scripts.make_synth_video import _load_bgr


def test_edge_01():
    """
    input: 'name="header_member.png"（git 管理下の実ファイル）'
    expected: 'ndim==3 かつ shape[2]==3 の ndarray が返る。同一パスの cv2.imread 結果と形状が一致する。'
    """
    img = _load_bgr("header_member.png")
    assert img.ndim == 3
    assert img.shape[2] == 3
    ref = cv2.imread(str(m.TEMPLATE_DIR / "header_member.png"),
                     cv2.IMREAD_COLOR)
    assert img.shape == ref.shape


def test_edge_02():
    """
    input: 'name="no_such_template.png"（存在しない）'
    expected: 'FileNotFoundError。メッセージは "テンプレートが見つかりません" と TEMPLATE_DIR 連結後の絶対パスを含む。'
    """
    with pytest.raises(FileNotFoundError) as excinfo:
        _load_bgr("no_such_template.png")
    msg = str(excinfo.value)
    assert "テンプレートが見つかりません" in msg
    assert str(m.TEMPLATE_DIR / "no_such_template.png") in msg


def test_edge_03():
    """
    input: 'name="sub/dir/x.png"（サブディレクトリ付き、cv2.imread は mock）'
    expected: 'imread に渡されるパス文字列は TEMPLATE_DIR に "sub/dir/x.png" を連結したものの str。'
    """
    with mock.patch.object(m.cv2, "imread",
                           return_value=np.zeros((2, 2, 3),
                                                 dtype=np.uint8)) as fake:
        _load_bgr("sub/dir/x.png")
    assert fake.call_args[0][0] == str(m.TEMPLATE_DIR / "sub/dir/x.png")


def test_edge_04():
    """
    input: 'cv2.imread が None を返す（mock）'
    expected: 'FileNotFoundError。メッセージに "テンプレートが見つかりません" を含む。'
    """
    with mock.patch.object(m.cv2, "imread", return_value=None):
        with pytest.raises(FileNotFoundError) as excinfo:
            _load_bgr("broken.png")
    assert "テンプレートが見つかりません" in str(excinfo.value)


def test_edge_05():
    """
    input: 'cv2.imread が sentinel ndarray を返す（mock）'
    expected: '返り値は sentinel と同一オブジェクト（is）。imread の 2 番目引数は cv2.IMREAD_COLOR。'
    """
    sentinel = np.zeros((1, 1, 3), dtype=np.uint8)
    with mock.patch.object(m.cv2, "imread", return_value=sentinel) as fake:
        result = _load_bgr("any.png")
    assert result is sentinel
    assert fake.call_args[0][1] == cv2.IMREAD_COLOR
