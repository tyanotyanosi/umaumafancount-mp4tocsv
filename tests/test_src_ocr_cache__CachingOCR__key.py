"""Tests for ``src.ocr.cache.CachingOCR._key``.

Specification: docs/00-Architecture/src_ocr_cache__CachingOCR__key.yaml

``_key`` combines the image's ``shape`` / ``dtype`` / ``tobytes()``
byte string into an MD5 hexadecimal digest string and uses it as the
cache key (staticmethod):

- a static method (``@staticmethod``) that does not take a ``self``
  argument
- updates ``hashlib.md5()`` with ``str(image.shape)`` (UTF-8),
  ``str(image.dtype)`` (UTF-8) and ``image.tobytes()``, in that order,
  and returns ``hexdigest()``
- the digest is identical when shape / dtype / bytes are all equal
  (deterministic) and differs when shape or dtype differs even if the
  byte string is identical (collision prevention: ``tobytes()`` does
  not encode the shape)

The regression test ``test_regression_shape_dtype_collision`` covers
bug ticket 2026-12-05-ocr-cache-key-shape-dtype (images with the same
byte length but different shape used to collide).

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: "image に shape / dtype / tobytes のいずれかの属性が存在しない"
  behavior: "AttributeError"
- condition: "image.tobytes() が bytes 以外の型を返す"
  behavior: "TypeError（hashlib.md5().update が送出）"
"""

from unittest import mock

import numpy as np

from src.ocr.cache import CachingOCR


def test_edge_01():
    """
    input: shape / dtype / バイト列がすべて同一の別オブジェクト image A, B
    expected: _key(A) == _key(B) となる（キーはオブジェクト同一性ではなく内容で決まる）
    """
    img_a = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    img_b = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    assert CachingOCR._key(img_a) == CachingOCR._key(img_b)


def test_edge_02():
    """
    input: バイト列が同一で shape のみ異なる画像 A, B（2x2 配列とその 1x4 変形）
    expected: _key(A) != _key(B) となる（形状を含むため衝突しない）
    """
    img_a = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    img_b = img_a.reshape(1, 4)
    assert img_a.tobytes() == img_b.tobytes()
    assert CachingOCR._key(img_a) != CachingOCR._key(img_b)


def test_edge_03():
    """
    input: バイト列が同一で dtype のみ異なる画像 A, B（view による再解釈）
    expected: _key(A) != _key(B) となる（型を含むため衝突しない）
    """
    img_a = np.array([[1, 2], [3, 4]], dtype=np.int8)
    img_b = img_a.view(np.uint8)  # 同一 shape・同一バイト列・異 dtype
    assert img_a.shape == img_b.shape
    assert img_a.tobytes() == img_b.tobytes()
    assert CachingOCR._key(img_a) != CachingOCR._key(img_b)


def test_edge_04():
    """
    input: 同一画像での2回目の _key 呼び出し
    expected: 1回目と同一のダイジェストが返る（決定的）
    """
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    assert CachingOCR._key(img) == CachingOCR._key(img)


def test_edge_05():
    """
    input: tobytes 属性を持たないオブジェクト（shape / dtype も持たない）
    expected: AttributeError が送出される（image.shape の参照時）
    """
    class _NoAttrs:
        pass

    obj = _NoAttrs()
    try:
        CachingOCR._key(obj)
        assert False, "AttributeError が送出されなかった"
    except AttributeError:
        pass


def test_edge_06():
    """
    input: tobytes() が bytes 以外の型（例: str）を返すオブジェクト
    expected: hashlib.md5().update が TypeError を送出する
    """
    img = mock.Mock()
    img.shape = (2, 2)
    img.dtype = "uint8"
    img.tobytes.return_value = "not-bytes"
    try:
        CachingOCR._key(img)
        assert False, "TypeError が送出されなかった"
    except TypeError:
        pass


def test_regression_shape_dtype_collision():
    """回帰テスト（チケット: ocr-cache-key-shape-dtype）:
    同一バイト長・異 shape / 異 dtype の画像が同一キャッシュキーになる
    衝突が起きないことを検証する。
    """
    base = np.array([[1, 2], [3, 4]], dtype=np.uint8)  # 2x2, 4 bytes
    reshaped = base.reshape(1, 4)  # 同一バイト列・異 shape
    flat_u8 = np.frombuffer(base.tobytes(), dtype=np.uint8)  # 1x4 相当の別 shape
    int16_view = np.frombuffer(base.tobytes(), dtype=np.int16)  # 異 dtype
    keys = {
        CachingOCR._key(base),
        CachingOCR._key(reshaped),
        CachingOCR._key(flat_u8),
        CachingOCR._key(int16_view),
    }
    assert len(keys) == len([base, reshaped, flat_u8, int16_view])