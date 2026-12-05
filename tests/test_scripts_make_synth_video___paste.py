"""Tests for ``scripts.make_synth_video._paste``.

Specification: docs/00-Architecture/scripts_make_synth_video___paste.yaml

``_paste`` clips ``patch`` to the frame boundary and pastes it at
``(x, y)`` in-place:

- ``fh, fw = frame.shape[:2]``; ``ph, pw = patch.shape[:2]``
- ``x0, y0 = max(0, x), max(0, y)``;
  ``x1, y1 = min(fw, x + pw), min(fh, y + ph)``
- if ``x1 <= x0 or y1 <= y0``: return immediately (no write)
- ``frame[y0:y1, x0:x1] = patch[y0 - y:y1 - y, x0 - x:x1 - x]``
- return value is ``None``; ``frame`` is modified in-place

Mocked / stand-in dependencies (per the test-generation rules):
- none needed (pure numpy arrays; 4x4 frames and 2x2 patches)

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: patch と frame でチャネル数が異なる
  behavior: numpy の代入で ValueError が送出され、そのまま伝播する（関数内の明示チェックなし）。
"""

import numpy as np

from scripts.make_synth_video import _paste


def _frame4():
    return np.zeros((4, 4), dtype=np.uint8)


def _patch2():
    return np.array([[1, 2], [3, 4]], dtype=np.uint8)


def test_edge_01():
    """
    input: '4x4 ゼロ frame、2x2 patch、(x=1, y=1)'
    expected: 'frame[1:3, 1:3] が patch と一致し、他領域は不変。返り値 None。'
    """
    frame = _frame4()
    patch = _patch2()
    result = _paste(frame, patch, 1, 1)
    assert result is None
    assert np.array_equal(frame[1:3, 1:3], patch)
    assert frame[0, 0] == 0
    assert frame[0, 3] == 0
    assert frame[3, 0] == 0
    assert frame[3, 3] == 0


def test_edge_02():
    """
    input: '4x4 frame、2x2 patch、(x=-1, y=-1)'
    expected: 'frame[0:1, 0:1] が patch[1:2, 1:2] と一致（負オフセット分は patch が切り出される）。'
    """
    frame = _frame4()
    patch = _patch2()
    _paste(frame, patch, -1, -1)
    assert np.array_equal(frame[0:1, 0:1], patch[1:2, 1:2])
    assert frame[1, 1] == 0


def test_edge_03():
    """
    input: '4x4 frame、2x2 patch、(x=10, y=1)（完全右外）'
    expected: 'frame は一切変更されない（x1 <= x0 で早期 return）。'
    """
    frame = _frame4()
    patch = _patch2()
    _paste(frame, patch, 10, 1)
    assert np.all(frame == 0)


def test_edge_04():
    """
    input: '4x4 frame、2x2 patch、(x=3, y=3)（右下 1x1 のみ重なり）'
    expected: 'frame[3, 3] だけが patch[0, 0] と一致し、patch の残り 3 要素は破棄される。'
    """
    frame = _frame4()
    patch = _patch2()
    _paste(frame, patch, 3, 3)
    assert frame[3, 3] == patch[0, 0]
    assert frame[2, 2] == 0
    assert frame[3, 2] == 0
    assert frame[2, 3] == 0


def test_edge_05():
    """
    input: '4x4 frame、2x2 patch、(x=4, y=0)（右辺ちょうど接触）'
    expected: 'frame は変更されない（x1 == x0 で早期 return）。'
    """
    frame = _frame4()
    patch = _patch2()
    _paste(frame, patch, 4, 0)
    assert np.all(frame == 0)


def test_edge_06():
    """
    input: '4x4 frame、2x2 patch、(y=-2, x=0)（上辺ちょうど接触）'
    expected: 'frame は変更されない（y1 == y0 で早期 return）。'
    """
    frame = _frame4()
    patch = _patch2()
    _paste(frame, patch, 0, -2)
    assert np.all(frame == 0)
