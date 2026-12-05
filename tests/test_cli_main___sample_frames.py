"""Tests for ``cli.main._sample_frames``.

Specification: docs/00-Architecture/cli_main___sample_frames.yaml

``_sample_frames`` iterates ``extractor.iter_frames(max_frames=...)``,
counts ``total``, and adopts frames according to ``diff_checker``:

- if ``diff_checker`` is not None, adopt only frames for which
  ``is_different(frame)`` is True (calling ``update(frame)`` for each
  adopted frame); if None, adopt every frame
- if ``quiet`` is False, print
  「  計 {total} フレームを処理し、{len(frames)} フレームを採用」
- return the list of adopted frames

Mocked / stand-in dependencies (per the test-generation rules):
``extractor`` is a ``MagicMock`` whose ``iter_frames`` returns an iterator
over stand-in frame objects (byte strings); ``diff_checker`` is a
``MagicMock`` whose ``is_different`` returns the configured sequence.
Frames are stand-in objects (no decoding happens in this function).

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "extractor.iter_frames の反復中、または is_different / update が例外を送出する"
  behavior: "例外は本関数で捕捉されず呼び出し側（process_video の try 節）へそのまま伝播する"
"""

from unittest import mock

from cli.main import _sample_frames


def _extractor(frames):
    """Create an extractor mock whose ``iter_frames`` yields ``frames``."""
    m = mock.MagicMock(name="extractor")
    m.iter_frames.return_value = iter(frames)
    return m


def test_edge_01(capsys):
    """
    input: diff_checker=None、extractor が3フレームを返す
    expected: 3フレーム全てがリスト順に返り、「  計 3 フレームを処理し、3 フレームを採用」が出力される
    """
    ex = _extractor([b"f0", b"f1", b"f2"])
    ret = _sample_frames(ex, 10, None)
    assert ret == [b"f0", b"f1", b"f2"]
    ex.iter_frames.assert_called_once_with(max_frames=10)
    out = capsys.readouterr().out
    assert "計 3 フレームを処理し、3 フレームを採用" in out


def test_edge_02(capsys):
    """
    input: diff_checker.is_different が True, False, True を返す、extractor が3フレームを返す
    expected: 1フレーム目と3フレーム目のみ採用され、update は採用された2回だけ呼ばれる; 表示は「計 3 ... 2 フレームを採用」
    """
    ex = _extractor([b"f0", b"f1", b"f2"])
    dc = mock.MagicMock(name="diff")
    dc.is_different.side_effect = [True, False, True]
    ret = _sample_frames(ex, 10, dc)
    assert ret == [b"f0", b"f2"]
    assert dc.update.call_args_list == [mock.call(b"f0"), mock.call(b"f2")]
    assert dc.is_different.call_count == 3
    out = capsys.readouterr().out
    assert "計 3 フレームを処理し、2 フレームを採用" in out


def test_edge_03(capsys):
    """
    input: diff_checker=None、extractor が空イテレータを返す
    expected: [] を返し「  計 0 フレームを処理し、0 フレームを採用」が出力される
    """
    ex = _extractor([])
    ret = _sample_frames(ex, 5, None)
    assert ret == []
    assert "計 0 フレームを処理し、0 フレームを採用" in capsys.readouterr().out


def test_edge_04(capsys):
    """
    input: quiet=True
    expected: 採用枚数の表示はされないが、戻り値は quiet=False と同一
    """
    ex = _extractor([b"f0", b"f1"])
    ret = _sample_frames(ex, 5, None, quiet=True)
    assert ret == [b"f0", b"f1"]
    assert capsys.readouterr().out == ""