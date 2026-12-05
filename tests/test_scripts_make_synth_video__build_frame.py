"""Tests for ``scripts.make_synth_video.build_frame``.

Specification: docs/00-Architecture/scripts_make_synth_video__build_frame.yaml

``build_frame`` builds one synthetic BGR frame by pasting the
badge/icon/label templates onto a white background at anchor-relative
positions:

- ``frame = np.full((FRAME_H, FRAME_W, 3), 255, dtype=np.uint8)``
- load badge / icon / label via ``_load_bgr``; ``bh = badge.shape[0]``
- for ``i in range(n_cards)``: ``by = BADGE_Y0 + i * CARD_PITCH``;
  paste badge at ``(BADGE_X, by)``, icon at ``(BADGE_X + ICON_DX,
  by + ICON_DY)``, label at ``(BADGE_X + LABEL_DX, by + bh + LABEL_DY)``
- return ``frame``

Mocked / stand-in dependencies (per the test-generation rules):
- none needed (the git-managed ``template/*.png`` assets are read for
  real; badge is 37x123 so rows (pitch 158) and the icon (dx 400) do
  not overlap the badge region)

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: テンプレート不在等で _load_bgr が FileNotFoundError
  behavior: 例外がそのまま伝播する（build_frame 内の捕捉なし）。
"""

import cv2
import numpy as np

import scripts.make_synth_video as m
from scripts.make_synth_video import build_frame


def _badge():
    return cv2.imread(str(m.TEMPLATE_DIR / "header_member.png"),
                       cv2.IMREAD_COLOR)


def test_edge_01():
    """
    input: 'build_frame()（既定 n_cards=3、実テンプレート）'
    expected: 'shape == (1440, 2560, 3) かつ dtype == uint8 の配列が返る。'
    """
    frame = build_frame()
    assert frame.shape == (m.FRAME_H, m.FRAME_W, 3)
    assert frame.shape == (1440, 2560, 3)
    assert frame.dtype == np.uint8


def test_edge_02():
    """
    input: 'n_cards=0'
    expected: '貼り付け 0 件で全画素 255。'
    """
    frame = build_frame(0)
    assert np.all(frame == 255)


def test_edge_03():
    """
    input: 'n_cards=-1'
    expected: 'range が空で n_cards=0 と同一（全画素 255）。'
    """
    frame = build_frame(-1)
    assert np.all(frame == 255)


def test_edge_04():
    """
    input: 'n_cards=1'
    expected: 'frame[BADGE_Y0:BADGE_Y0+bh, BADGE_X:BADGE_X+bw] が header_member.png の読み込み結果と一致（bw は badge の幅）。2 列目以降のバッジ位置は白のまま。'
    """
    badge = _badge()
    bh, bw = badge.shape[:2]
    frame = build_frame(1)
    assert np.array_equal(
        frame[m.BADGE_Y0:m.BADGE_Y0 + bh, m.BADGE_X:m.BADGE_X + bw],
        badge,
    )
    y2 = m.BADGE_Y0 + m.CARD_PITCH
    assert np.all(frame[y2:y2 + bh, m.BADGE_X:m.BADGE_X + bw] == 255)


def test_edge_05():
    """
    input: 'n_cards=3'
    expected: 'by = BADGE_Y0, BADGE_Y0+CARD_PITCH, BADGE_Y0+2*CARD_PITCH の 3 列すべてで badge テンプレート左上画素が一致する。'
    """
    badge = _badge()
    bh, bw = badge.shape[:2]
    frame = build_frame(3)
    for i in range(3):
        by = m.BADGE_Y0 + i * m.CARD_PITCH
        assert np.array_equal(
            frame[by:by + bh, m.BADGE_X:m.BADGE_X + bw], badge
        )


def test_edge_06():
    """
    input: 'build_frame() を 2 回呼ぶ'
    expected: '内容は等しいが別オブジェクト（is ではない）。一方を書き換えても他方は不変。'
    """
    f1 = build_frame()
    f2 = build_frame()
    assert f1 is not f2
    assert np.array_equal(f1, f2)
    f1[0, 0, 0] = 0
    assert f2[0, 0, 0] == 255
