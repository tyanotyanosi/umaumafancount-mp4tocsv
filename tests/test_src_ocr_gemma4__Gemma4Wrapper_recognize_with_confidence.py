"""``src.ocr.gemma4.Gemma4Wrapper.recognize_with_confidence`` のテスト。

仕様書: docs/00-Architecture/src_ocr_gemma4__Gemma4Wrapper_recognize_with_confidence.yaml

``recognize_with_confidence`` は未実装の fail-fast スタブであり、
いかなる入力でも ``NotImplementedError`` を送出する。モデル読み込み
（``_ensure_model``）も行わないため、transformers / torch が未インストール
でも ``ImportError`` にはならない。

旧実装（``_ensure_model()`` 後に ``[]`` を返すサイレント空結果）から
NotImplementedError 送出に変更された挙動を確認する。
"""

import sys

import pytest

from src.ocr.gemma4 import Gemma4Wrapper

MESSAGE = "Gemma4エンジンは未実装のため使用できません"


def test_edge_01():
    """
    input: 'image = None, self._model は None でない（モデル読み込み済み）'
    expected: 'NotImplementedError が送出される。self._model は変わらない。モデル読み込み試みは行われない'
    """
    inst = Gemma4Wrapper()
    sentinel = object()
    inst._model = sentinel
    with pytest.raises(NotImplementedError) as excinfo:
        inst.recognize_with_confidence(None)
    assert MESSAGE in str(excinfo.value)
    assert inst._model is sentinel
    assert "transformers" not in sys.modules


def test_edge_02():
    """
    input: 'image = None, self._model is None（モデル未読み込み）'
    expected: 'NotImplementedError が送出される。モデル読み込み試行は行われず self._model は None のまま'
    """
    inst = Gemma4Wrapper()
    assert inst._model is None
    with pytest.raises(NotImplementedError) as excinfo:
        inst.recognize_with_confidence(None)
    assert MESSAGE in str(excinfo.value)
    assert inst._model is None
    assert "transformers" not in sys.modules


def test_edge_03():
    """
    input: 'image = 任意のオブジェクト（型・内容検証なし）'
    expected: '入力の値に依らず常に NotImplementedError が送出される'
    """
    inst = Gemma4Wrapper("/fake/model")
    with pytest.raises(NotImplementedError):
        inst.recognize_with_confidence(object())