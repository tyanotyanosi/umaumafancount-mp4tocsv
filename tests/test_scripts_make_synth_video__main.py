"""Tests for ``scripts.make_synth_video.main``.

Specification: docs/00-Architecture/scripts_make_synth_video__main.yaml

``main`` generates the synthetic MP4 and prints a detector smoke
check; it always returns 0 (a detection miss does not fail CI):

- ``frame = build_frame()``; ``out = write_video(OUT, N_FRAMES, frame)``
- function-local ``from src.video.card_detector import CardDetector``
- ``cards = CardDetector(str(TEMPLATE_DIR)).detect(frame)``
- print the「synthetic video: ...」and「detector check: ...」lines
- if not cards: print the warning line
- return 0

Mocked / stand-in dependencies (per the test-generation rules):
- ``scripts.make_synth_video.build_frame`` is patched with a sentinel
  returner (no template reads)
- ``scripts.make_synth_video.write_video`` is patched with a MagicMock
  returning a stand-in output path (no MP4 is written)
- ``src.video.card_detector.CardDetector`` is patched with a stand-in
  class returning scripted card lists (the real detector is not run)

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: build_frame / write_video からの例外（テンプレート不在、VideoWriter 失敗）
  behavior: 捕捉されず伝播する（main 内に try/except なし）。
- condition: src.video.card_detector の import 失敗、または detect の例外
  behavior: 捕捉されず伝播する（「検出 0 件」との区別はされない）。
"""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import scripts.make_synth_video as m
from scripts.make_synth_video import main


def _fake_detector_cls(cards, instances):
    """Build a stand-in CardDetector class recording construction."""
    class _FakeDetector:
        def __init__(self, template_dir):
            self.template_dir = template_dir
            self.detect_frames = []
            instances.append(self)

        def detect(self, frame):
            self.detect_frames.append(frame)
            return cards

    return _FakeDetector


@contextmanager
def _patched(sentinel, cards, instances):
    """Patch build_frame / write_video / CardDetector; yield mocks."""
    detector_cls = _fake_detector_cls(cards, instances)
    out_path = Path("synthetic.mp4")
    with mock.patch("scripts.make_synth_video.build_frame",
                    return_value=sentinel) as bf, \
         mock.patch("scripts.make_synth_video.write_video",
                    return_value=out_path) as wv, \
         mock.patch("src.video.card_detector.CardDetector",
                    new=detector_cls):
        yield bf, wv


def test_edge_01(capsys):
    """
    input: 'build_frame / write_video / CardDetector を mock し、detect がカード 2 件を返す'
    expected: '返り値 0。標準出力に "detector check: 2 cards" 行があり、警告行は無い。'
    """
    sentinel = object()
    cards = [SimpleNamespace(), SimpleNamespace()]
    instances = []
    with _patched(sentinel, cards, instances):
        code = main()
    assert code == 0
    out = capsys.readouterr().out
    assert "detector check: 2 cards" in out
    assert "synthetic video:" in out
    assert "警告" not in out


def test_edge_02(capsys):
    """
    input: 'mock の detect が 0 件を返す'
    expected: '返り値 0 で、標準出力に "警告: 合成フレームからカードを検出できませんでした" を含む行が出る。'
    """
    sentinel = object()
    instances = []
    with _patched(sentinel, [], instances):
        code = main()
    assert code == 0
    out = capsys.readouterr().out
    assert "警告: 合成フレームからカードを検出できませんでした" in out
    assert "detector check: 0 cards" in out


def test_edge_03(capsys):
    """
    input: 'write_video の呼び出し引数を記録（mock）'
    expected: 'write_video は (OUT, N_FRAMES, frame) の 3 引数で 1 回呼ばれ、frame は build_frame の返り値と同一。'
    """
    sentinel = object()
    instances = []
    with _patched(sentinel, [SimpleNamespace()], instances) as (_, wv):
        main()
    assert wv.call_count == 1
    assert wv.call_args == mock.call(m.OUT, m.N_FRAMES, sentinel)
    capsys.readouterr()


def test_edge_04(capsys):
    """
    input: 'CardDetector の構築引数を記録（mock）'
    expected: 'CardDetector は str(TEMPLATE_DIR) を 1 引数で構築され、detect には build_frame の返り値が渡される。'
    """
    sentinel = object()
    instances = []
    with _patched(sentinel, [SimpleNamespace()], instances):
        main()
    assert len(instances) == 1
    assert instances[0].template_dir == str(m.TEMPLATE_DIR)
    assert instances[0].detect_frames == [sentinel]
    capsys.readouterr()
