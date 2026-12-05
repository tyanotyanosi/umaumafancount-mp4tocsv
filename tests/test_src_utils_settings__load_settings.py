"""Tests for ``src.utils.settings.load_settings``.

Specification: docs/00-Architecture/src_utils_settings__load_settings.yaml

``load_settings`` reads the YAML settings file; when the file is missing,
empty, or invalid YAML, it emits a warning log and returns an empty dict so
that processing continues with all default values:

- Determine path p: if settings_path is truthy, ``Path(settings_path)``;
  otherwise ``data_path('config/settings.yaml')``
- If p does not exist, emit a warning log and return ``{}``
- Open the file in utf-8; if ``yaml.safe_load(f)`` is truthy and a dict,
  return it; otherwise (falsy, or a non-dict truthy value such as a list)
  return ``{}``
- On ``OSError`` / ``UnicodeDecodeError`` / ``yaml.YAMLError``, emit a
  warning log and return ``{}``

Mocked / stand-in dependencies: ``src.utils.settings.data_path`` is patched
to return a non-existent path in a temporary directory (its implementation
is outside the read scope); the settings files are real files created in a
temporary directory. ``open`` / ``yaml.safe_load`` / the warning logging run
real (log records are captured with ``caplog``).

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "ファイルの読み込み・解析中にOSError / UnicodeDecodeError / yaml.YAMLErrorが発生する"
  behavior: "例外を捕捉しwarningログを出力して{}を返す。外部に例外は送出されない。"
"""

import shutil
import tempfile
from pathlib import Path
from unittest import mock

from src.utils.settings import load_settings


def _tmp_dir():
    """Create a temporary directory under the session workspace."""
    workspace = Path(__file__).resolve().parent.parent
    return Path(tempfile.mkdtemp(dir=workspace))


def test_edge_01(caplog):
    """
    input: settings_path=Noneで、data_path('config/settings.yaml')の解決先が存在しない
    expected: warningログを出力し{}を返す。例外は送出されない。
    """
    tmp = _tmp_dir()
    try:
        missing = tmp / "missing_settings.yaml"
        with mock.patch("src.utils.settings.data_path", return_value=missing):
            ret = load_settings()
        assert ret == {}
        assert "設定ファイルが見つかりません" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_02(caplog):
    """
    input: settings_pathが実在しないファイルを指す
    expected: warningログを出力し{}を返す。例外は送出されない。
    """
    tmp = _tmp_dir()
    try:
        missing = tmp / "nope.yaml"
        ret = load_settings(str(missing))
        assert ret == {}
        assert "設定ファイルが見つかりません" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_03(caplog):
    """
    input: settings_pathが空文字列
    expected: 空文字列はfalsyのためNoneと同じ扱いになり、data_pathでconfig/settings.yamlを探す。
    """
    tmp = _tmp_dir()
    try:
        missing = tmp / "missing_settings.yaml"
        with mock.patch("src.utils.settings.data_path", return_value=missing) \
                as mock_dp:
            ret = load_settings("")
        assert ret == {}
        mock_dp.assert_called_once_with("config/settings.yaml")
        assert "設定ファイルが見つかりません" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_04(caplog):
    """
    input: ファイルが存在し内容が空（yaml.safe_loadがNoneを返す）
    expected: {}を返す。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("", encoding="utf-8")
        ret = load_settings(str(p))
        assert ret == {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_05(caplog):
    """
    input: ファイルに有効なmapping YAMLがある
    expected: 解析されたmapping dictをそのまま返す。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("video:\n  frame_interval: 2.5\n",
                     encoding="utf-8")
        ret = load_settings(str(p))
        assert ret == {"video": {"frame_interval": 2.5}}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_06(caplog):
    """
    input: ファイルにmapping以外（list・文字列等）のYAMLがある
    expected: dictでないためwarningログを出力し{}を返す。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("- a\n- b\n", encoding="utf-8")
        ret = load_settings(str(p))
        assert ret == {}
        assert "設定ファイルの形式が不正です" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_07(caplog):
    """
    input: ファイルにyaml.YAMLErrorを引き起こす内容がある
    expected: warningログを出力し{}を返す。例外は送出されない。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("a: b: c\n", encoding="utf-8")
        ret = load_settings(str(p))
        assert ret == {}
        assert "設定ファイルの読み込みに失敗しました" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_08(caplog):
    """
    input: settings_pathにpathlib.Pathオブジェクトを渡す
    expected: Path(settings_path)はsame valueのためそのまま使用され、文字列指定と同様に読み込まれる。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("ocr:\n  engine: meiki\n", encoding="utf-8")
        ret = load_settings(p)
        assert ret == {"ocr": {"engine": "meiki"}}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_09(caplog):
    """
    input: ファイルが存在するが読み込み時にOSErrorが発生する（openが失敗する）
    expected: warningログを出力し{}を返す。例外は送出されない。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_text("a: 1\n", encoding="utf-8")
        with mock.patch("builtins.open", side_effect=OSError("boom")):
            ret = load_settings(str(p))
        assert ret == {}
        assert "設定ファイルの読み込みに失敗しました" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_10(caplog):
    """
    input: ファイルのバイト列が有効なUTF-8でない（Shift-JISで保存された日本語を含む）
    expected: UnicodeDecodeErrorを捕捉しwarningログを出力して{}を返す。例外は送出されない。
    """
    tmp = _tmp_dir()
    try:
        p = tmp / "settings.yaml"
        p.write_bytes("video:\n  note: アニメ光\n".encode("shift_jis"))
        ret = load_settings(str(p))
        assert ret == {}
        assert "設定ファイルの読み込みに失敗しました" in caplog.text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)