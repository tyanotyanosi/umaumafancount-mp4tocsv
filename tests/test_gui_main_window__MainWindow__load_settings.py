"""Tests for ``gui.main_window.MainWindow._load_settings``.

Specification: docs/00-Architecture/gui_main_window__MainWindow__load_settings.yaml

``_load_settings`` delegates to ``src.utils.settings.load_settings()``:
it reads the settings file resolved by ``data_path("config/settings.yaml")``
and returns ``yaml.safe_load(f) or {}`` (falsy parse results such as
``None``, an empty dict, or ``0`` become ``{}``; non-dict truthy results
such as a list also become ``{}``). When the file is missing, empty,
invalid YAML (OSError / UnicodeDecodeError / yaml.YAMLError), it emits a
warning log and returns ``{}`` so the GUI keeps running (behaviour change:
previously invalid YAML propagated and crashed ``MainWindow.__init__``).
``self`` is not used in the function body.

Mocked / stand-in dependencies (per the test-generation rules): the
``MainWindow`` instance is created without running ``__init__``
(``object.__new__``); ``data_path`` is patched (wherever it is bound:
``src.utils.app_paths``, ``src.utils.settings`` and ``gui.main_window``)
to return a path inside a temporary directory, and the settings file
content is written per test.

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: ファイルのバイト列が有効な UTF-8 ではない
  behavior: 読み取り時の UnicodeDecodeError は load_settings で捕捉され、警告ログを出して {} を返す（伝播しない）
"""

import contextlib
import tempfile
from pathlib import Path
from unittest import mock

import gui.main_window as gui_main_window
from gui.main_window import MainWindow


def _make_self():
    """Build a ``MainWindow`` instance without running ``__init__``."""
    return object.__new__(MainWindow)


@contextlib.contextmanager
def _patched_data_path(settings_file):
    """Patch ``data_path`` (wherever it is bound) to return ``settings_file``."""
    import src.utils.app_paths as app_paths
    import src.utils.settings as settings_mod

    patches = [
        mock.patch.object(app_paths, "data_path", return_value=settings_file),
        mock.patch.object(settings_mod, "data_path", return_value=settings_file),
    ]
    if hasattr(gui_main_window, "data_path"):
        patches.append(
            mock.patch.object(gui_main_window, "data_path", return_value=settings_file)
        )
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in reversed(patches):
            patch.stop()


def _write_settings(tmp_path, content):
    """Create ``tmp_path/config/settings.yaml`` with the given text content."""
    settings_file = tmp_path / "config" / "settings.yaml"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(content, encoding="utf-8")
    return settings_file


def test_edge_01():
    """
    input: 設定ファイルが存在しない
    expected: 例外なしで {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = tmp_path / "config" / "settings.yaml"
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {}


def test_edge_02():
    """
    input: 設定ファイルが存在し、内容が空ファイルまたは null スカラー
    expected: yaml.safe_load が None を返すため {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "")
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {}


def test_edge_03():
    """
    input: 設定ファイルが存在し、内容がスカラー 0
    expected: 0 が偽値のため {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "0")
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {}


def test_edge_04():
    """
    input: 設定ファイルが存在し、内容が YAML マッピング
    expected: 内容を解析した dict を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "a: 1\nb: 2\n")
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {"a": 1, "b": 2}


def test_edge_05(caplog):
    """
    input: 設定ファイルが存在し、内容が YAML シーケンス
    expected: dict でないため警告ログを出して {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "- 1\n- 2\n")
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {}
    assert "設定ファイルの形式が不正です" in caplog.text


def test_edge_06(caplog):
    """
    input: 設定ファイルが存在し、内容が不正な YAML（挙動変更: クラッシュせず続行する）
    expected: 例外を送出せず、警告ログを出して {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "a: b: c\n")
    with _patched_data_path(settings_file):
        result = self._load_settings()
    assert result == {}
    assert "設定ファイルの読み込みに失敗しました" in caplog.text


def test_edge_07(caplog):
    """
    input: 設定ファイルが存在するが読み込み時に OSError が発生する（open が失敗する）
    expected: 例外を送出せず、警告ログを出して {} を返す
    """
    self = _make_self()
    tmp_path = Path(tempfile.mkdtemp())
    settings_file = _write_settings(tmp_path, "a: 1\n")
    with _patched_data_path(settings_file), \
            mock.patch("builtins.open", side_effect=OSError("boom")):
        result = self._load_settings()
    assert result == {}
    assert "設定ファイルの読み込みに失敗しました" in caplog.text