"""Tests for ``cli.main._report_cache_stats``.

Specification: docs/00-Architecture/cli_main___report_cache_stats.yaml

``_report_cache_stats`` walks ``(name_ocr, name_ocr_low, fan_ocr)`` and,
for each engine that is a ``CachingOCR``, reads ``eng.stats``
(hits / misses / unique), computes the hit rate
(``hits / (hits + misses) * 100``, or ``0.0`` when ``hits + misses == 0``)
and prints 「OCRキャッシュ ({eng.name}): ヒット ... / ミス ...（キャッシュ種別 ...、ヒット率 ...%）」
(independent of quiet).

Mocked / stand-in dependencies (per the test-generation rules):
CachingOCR stand-ins are ``mock.Mock(spec=CachingOCR)`` objects with
``name`` / ``stats`` attributes set (``spec=CachingOCR`` makes the
``isinstance`` check in the function pass, following the pattern of
``tests/test_cli_main__process_video.py``).

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "eng が CachingOCR だが .stats / .name 属性を持たない、または stats のキーが不足している"
  behavior: "AttributeError / KeyError が本関数で捕捉されず呼び出し側へ伝播する"
"""

from unittest import mock

from cli.main import _report_cache_stats
from src.ocr.cache import CachingOCR


def _caching(name, hits, misses, unique):
    """Create a CachingOCR stand-in with the given stats."""
    eng = mock.Mock(spec=CachingOCR)
    eng.name = name
    eng.stats = {"name": name, "hits": hits, "misses": misses, "unique": unique}
    return eng


def test_edge_01(capsys):
    """
    input: 3エンジンとも CachingOCR（stats: hits=3, misses=1, unique=4 ほか）
    expected: 3行出力され、ヒット率は 75%（3 / 4 * 100）
    """
    n = _caching("name", 3, 1, 4)
    low = _caching("name_low", 0, 2, 2)
    fan = _caching("fan", 1, 1, 2)
    _report_cache_stats(n, low, fan)
    out = capsys.readouterr().out
    assert "OCRキャッシュ (name): ヒット 3 / ミス 1（キャッシュ種別 4、ヒット率 75%）" in out
    assert "OCRキャッシュ (name_low): ヒット 0 / ミス 2（キャッシュ種別 2、ヒット率 0%）" in out
    assert "OCRキャッシュ (fan): ヒット 1 / ミス 1（キャッシュ種別 2、ヒット率 50%）" in out


def test_edge_02(capsys):
    """
    input: name_ocr_low=None、残り2エンジンが CachingOCR
    expected: None はスキップされ2行のみ出力される（gemma4 エンジン時の典型形）
    """
    n = _caching("name", 1, 0, 1)
    fan = _caching("fan", 1, 1, 2)
    _report_cache_stats(n, None, fan)
    out = capsys.readouterr().out
    assert out.count("OCRキャッシュ") == 2
    assert "OCRキャッシュ (name)" in out
    assert "OCRキャッシュ (fan)" in out


def test_edge_03(capsys):
    """
    input: CachingOCR の stats が hits=0, misses=0
    expected: ヒット率は 0.0 となり「ヒット率 0%」と出力される（ZeroDivisionError にはならない）
    """
    _report_cache_stats(_caching("name", 0, 0, 0), None, None)
    out = capsys.readouterr().out
    assert "OCRキャッシュ (name): ヒット 0 / ミス 0（キャッシュ種別 0、ヒット率 0%）" in out


def test_edge_04(capsys):
    """
    input: 3エンジンとも CachingOCR でない（素のエンジンのみの設定）
    expected: 何も出力されない
    """
    plain = mock.Mock(name="plain")
    _report_cache_stats(plain, None, plain)
    assert capsys.readouterr().out == ""