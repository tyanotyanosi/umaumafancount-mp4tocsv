"""Tests for ``gui.settings_dialog.SettingsDialog._load_settings``.

Specification: docs/00-Architecture/gui_settings_dialog__SettingsDialog__load_settings.yaml

``_load_settings`` delegates to
``src.utils.settings.load_settings(self.settings_file)``: it reads the
settings file pointed to by ``self.settings_file``, parses it as YAML, and
returns the parse result (``{}`` when the file is missing, the parse result
is falsy or not a dict, or loading fails with OSError / UnicodeDecodeError
/ yaml.YAMLError -- a warning log is emitted in the latter cases).

The return value is always a dict.

Mocked / stand-in dependencies (per the test-generation rules): the
``SettingsDialog`` instance is created without running ``__init__``
(``object.__new__``); ``self.settings_file`` is a real ``pathlib.Path`` in
a temporary directory whose contents are written per test. ``yaml.safe_load``
runs real.

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "ファイルのバイト列が有効な UTF-8 ではない"
  behavior: "UnicodeDecodeError は load_settings で捕捉され、警告ログを出して {} を返す（伝播しない）"
"""

import tempfile
from pathlib import Path
from unittest import mock

from gui.settings_dialog import SettingsDialog


def _make_self(settings_file):
    """Build a ``SettingsDialog`` instance (without running ``__init__``)
    with ``settings_file`` set per test."""
    self = object.__new__(SettingsDialog)
    self.settings_file = settings_file
    return self


def test_edge_01():
    """
    input: self.settings_file が存在しない
    expected: {} を返す；ファイルはオープンされない
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    self = _make_self(settings_file)
    assert self._load_settings() == {}
    assert not settings_file.exists()


def test_edge_02():
    """
    input: ファイルが存在し 0 バイト（空ファイル）
    expected: yaml.safe_load が None を返すため {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_bytes(b"")
    self = _make_self(settings_file)
    assert self._load_settings() == {}


def test_edge_03():
    """
    input: ファイルの内容が 'null'
    expected: 解析結果 None（偽値）のため {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("null", encoding="utf-8")
    self = _make_self(settings_file)
    assert self._load_settings() == {}


def test_edge_04():
    """
    input: ファイルが存在し、内容が "video:" と "  frame_interval: 1.5" の 2 行（YAML mapping）
    expected: {"video": {"frame_interval": 1.5}} に等しい dict を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("video:\n  frame_interval: 1.5\n",
                            encoding="utf-8")
    self = _make_self(settings_file)
    assert self._load_settings() == {"video": {"frame_interval": 1.5}}


def test_edge_05():
    """
    input: ファイルの内容が '{}'
    expected: 解析結果が空 dict（偽値）のため {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("{}", encoding="utf-8")
    self = _make_self(settings_file)
    assert self._load_settings() == {}


def test_edge_06():
    """
    input: ファイルの内容が '[]'
    expected: 解析結果が空 list（偽値）のため {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("[]", encoding="utf-8")
    self = _make_self(settings_file)
    assert self._load_settings() == {}


def test_edge_07(caplog):
    """
    input: ファイルの内容が 'hello'（truthy な非 mapping スカラー）
    expected: dict でないため警告ログを出して {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("hello", encoding="utf-8")
    self = _make_self(settings_file)
    ret = self._load_settings()
    assert ret == {}
    assert "設定ファイルの形式が不正です" in caplog.text


def test_edge_08(caplog):
    """
    input: 設定ファイルが存在するが不正な YAML（構文エラー、挙動変更: 伝播せず続行する）
    expected: 例外を送出せず、警告ログを出して {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("a: b: c\n", encoding="utf-8")
    self = _make_self(settings_file)
    ret = self._load_settings()
    assert ret == {}
    assert "設定ファイルの読み込みに失敗しました" in caplog.text


def test_edge_09(caplog):
    """
    input: 設定ファイルが存在するが開けない（open が OSError を送出、挙動変更: 伝播せず続行する）
    expected: 例外を送出せず、警告ログを出して {} を返す
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("a: 1\n", encoding="utf-8")
    self = _make_self(settings_file)
    with mock.patch("builtins.open", side_effect=OSError("boom")):
        ret = self._load_settings()
    assert ret == {}
    assert "設定ファイルの読み込みに失敗しました" in caplog.text
