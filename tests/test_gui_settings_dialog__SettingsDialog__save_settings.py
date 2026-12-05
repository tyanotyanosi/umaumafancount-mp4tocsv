"""Tests for ``gui.settings_dialog.SettingsDialog._save_settings``.

Specification: docs/00-Architecture/gui_settings_dialog__SettingsDialog__save_settings.yaml

``_save_settings`` validates and converts the UI input values, reads the
current settings file (read-modify-write), merges the dialog-managed
``video`` / ``ocr`` / ``name_mapping`` keys onto that base so that
dialog-unmanaged sections are preserved, and persists the merged mapping:

- Step 1: parse interval (float), diff_threshold (float),
  mapping_threshold (int) from the UI variables
- Step 2: on ValueError, show the "設定エラー" dialog and return (no file
  read or write at all)
- Step 3: if the settings file exists, read it with yaml.safe_load; if the
  parse result is a dict it becomes the merge base
- Step 4: if the parse result is not a dict (corrupt file / OSError /
  non-mapping), back the original file up to ``<name>.bak`` and use ``{}``
  as the base
- Step 5: ensure video/ocr sections via setdefault on the base; write
  frame_interval, enable_diff_check, diff_threshold, diff_only, engine
- Step 6: ensure name_mapping section via setdefault; write file
  (.strip() applied), enable, edit_distance_threshold, warn_on_approx,
  unmapped_action
- Step 7: replace ``self.config`` with the merged mapping, create the
  parent directory (parents=True, exist_ok=True) and dump the merged
  mapping with yaml.dump (utf-8, allow_unicode=True,
  default_flow_style=False)

The function returns ``None`` on every path.

Regression (A1): when the settings file is corrupt the dialog opens with
``config={}``; without the merge/backup the save would silently drop every
dialog-unmanaged section. ``test_regression_01``..``test_regression_03``
cover the merge, the corrupt-file ``.bak`` backup, and the non-mapping
backup.

Mocked / stand-in dependencies (per the test-generation rules): the
``SettingsDialog`` instance is created without running ``__init__``
(``object.__new__``); the 10 UI variables are minimal fakes whose
``.get()`` returns the per-test value; ``self.config`` is a real dict;
``self.settings_file`` is a real ``pathlib.Path`` in a temporary directory
(the file is really written and re-read for assertions);
``gui.settings_dialog.messagebox`` is patched with a mock so the
"設定エラー" dialog call is recorded instead of shown.

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "self.config が dict でない（例、_load_settings が非 mapping を返した場合）"
  behavior: "現仕様では保存のベースは self.config ではなくファイル現在内容（または {}）のため、self.config の型は保存成否に影響しない（保存後 self.config はマージ結果に差し替えられる）"
- condition: "設定ファイルのバイト列が有効な UTF-8 ではない（UnicodeDecodeError）"
  behavior: "捕捉されず呼び出し側に伝播する。ファイルは上書きされない"
- condition: "破損・非 mapping 検知後の .bak 退避（read_bytes / write_bytes）が失敗（OSError）"
  behavior: "例外は捕捉されず呼び出し側に伝播する。上書きに進まないため既存データは失われない"
- condition: "親ディレクトリ作成またはファイル書き込みが失敗（権限・ディスク等）"
  behavior: "OSError のサブクラス（例 PermissionError）が呼び出し側に伝播する（本関数では捕捉されない）"
"""

import math
import tempfile
from pathlib import Path
from unittest import mock

import yaml

from gui.settings_dialog import SettingsDialog


class _Var:
    """Minimal stand-in for a Tk variable: ``.get()`` returns the fixed
    value set for the test."""

    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def _make_self(config, settings_file, overrides=None):
    """Build a ``SettingsDialog`` instance (without running ``__init__``)
    with valid default UI values, then apply per-test overrides."""
    self = object.__new__(SettingsDialog)
    self.config = config
    self.settings_file = settings_file
    values = {
        "interval_var": "0.5",
        "diff_threshold_var": "0.3",
        "name_mapping_threshold_var": "5",
        "diff_var": True,
        "diff_only_var": False,
        "ocr_engine_var": "rapidocr",
        "name_mapping_file_var": "map.csv",
        "name_mapping_enable_var": True,
        "name_mapping_warn_var": True,
        "name_mapping_action_var": "skip",
    }
    values.update(overrides or {})
    for name, value in values.items():
        setattr(self, name, _Var(value))
    return self


def _load_yaml(settings_file):
    with open(settings_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_self_from_file(settings_file, overrides=None):
    """Build a ``SettingsDialog`` instance (without running ``__init__``)
    whose ``self.config`` is produced by the real ``_load_settings`` against
    ``settings_file`` (simulating what ``__init__`` does when the dialog is
    opened), with the default UI values from ``_make_self``."""
    self = _make_self(None, settings_file, overrides)
    self.config = SettingsDialog._load_settings(self)
    return self


def test_edge_01():
    """
    input: interval_var.get() が 'abc'（他は有効な値）
    expected: 「設定エラー」（フレーム間隔・差分閾値・編集距離閾値には有効な数値を入力してください。）ダイアログを表示；None を返す；self.config は変更されずファイルも書かれない
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    self = _make_self({}, settings_file, {"interval_var": "abc"})
    with mock.patch("gui.settings_dialog.messagebox") as mb:
        ret = self._save_settings()
    assert ret is None
    mb.showerror.assert_called_once()
    assert mb.showerror.call_args[0][0] == "設定エラー"
    assert self.config == {}
    assert not settings_file.exists()


def test_edge_02():
    """
    input: name_mapping_threshold_var.get() が '3.5'
    expected: int('3.5') が ValueError を起こすため同じ「設定エラー」ダイアログを表示；None を返す；ファイルは書かれない
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    self = _make_self({}, settings_file,
                      {"name_mapping_threshold_var": "3.5"})
    with mock.patch("gui.settings_dialog.messagebox") as mb:
        ret = self._save_settings()
    assert ret is None
    mb.showerror.assert_called_once()
    assert mb.showerror.call_args[0][0] == "設定エラー"
    assert self.config == {}
    assert not settings_file.exists()


def test_edge_03():
    """
    input: interval_var.get() が 'nan'（他は有効な値）
    expected: float('nan') は成功するためエラーなし；video.frame_interval が NaN として保存され（YAML ファイルには .nan として書き込まれ）、残りの値も通常どおり保存される
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    self = _make_self({}, settings_file, {"interval_var": "nan"})
    with mock.patch("gui.settings_dialog.messagebox") as mb:
        ret = self._save_settings()
    assert ret is None
    mb.showerror.assert_not_called()
    assert math.isnan(self.config["video"]["frame_interval"])
    data = _load_yaml(settings_file)
    assert math.isnan(data["video"]["frame_interval"])
    assert ".nan" in settings_file.read_text(encoding="utf-8")
    # 残りの値も通常どおり保存される
    assert data["video"]["diff_threshold"] == 0.3
    assert data["name_mapping"]["edit_distance_threshold"] == 5


def test_edge_04():
    """
    input: name_mapping_file_var.get() が '  map.csv  '
    expected: name_mapping.file == 'map.csv'（先頭・末尾の空白は .strip() で除去される）
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    self = _make_self({}, settings_file,
                      {"name_mapping_file_var": "  map.csv  "})
    with mock.patch("gui.settings_dialog.messagebox") as mb:
        ret = self._save_settings()
    assert ret is None
    mb.showerror.assert_not_called()
    assert self.config["name_mapping"]["file"] == "map.csv"
    data = _load_yaml(settings_file)
    assert data["name_mapping"]["file"] == "map.csv"


def test_regression_01():
    """
    input: dialog 未管理セクション（card_detection / general / output / ocr.cache / video.resolution）を含む有効な settings.yaml が存在し、ダイアログを開いて保存する
    expected: 保存後も未管理セクションがファイルに保持され、dialog 管理セクションは UI 値で更新される。.bak は作られない（正常系の挙動不変）
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text(
        "card_detection:\n"
        "  min_area: 120\n"
        "  max_area: 900\n"
        "general:\n"
        "  language: ja\n"
        "output:\n"
        "  csv_path: out.csv\n"
        "video:\n"
        "  frame_interval: 1.0\n"
        "  resolution: 1080\n"
        "  diff_threshold: 0.1\n"
        "ocr:\n"
        "  engine: meiki\n"
        "  cache:\n"
        "    enabled: true\n",
        encoding="utf-8")
    self = _make_self_from_file(settings_file)
    assert self.config["card_detection"]["min_area"] == 120
    ret = self._save_settings()
    assert ret is None
    data = _load_yaml(settings_file)
    assert data["card_detection"] == {"min_area": 120, "max_area": 900}
    assert data["general"] == {"language": "ja"}
    assert data["output"] == {"csv_path": "out.csv"}
    assert data["video"]["resolution"] == 1080
    assert data["video"]["frame_interval"] == 0.5
    assert data["video"]["diff_threshold"] == 0.3
    assert data["ocr"]["cache"] == {"enabled": True}
    assert data["ocr"]["engine"] == "rapidocr"
    assert data["name_mapping"]["file"] == "map.csv"
    assert self.config["card_detection"] == {"min_area": 120, "max_area": 900}
    assert not (tmp / "settings.yaml.bak").exists()


def test_regression_02():
    """
    input: 破損（構文エラー）の settings.yaml が存在し、config={} の状態でダイアログを開いて保存する（A1回帰）
    expected: 上書き前に元ファイルが settings.yaml.bak へ退避され内容がそのまま保持される。新しい settings.yaml は解析可能で dialog 管理セクションを含む（データ損失なし・クラッシュなし）
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    broken = "card_detection: [unclosed\n  : : :\n"
    settings_file.write_text(broken, encoding="utf-8")
    self = _make_self_from_file(settings_file)
    assert self.config == {}
    ret = self._save_settings()
    assert ret is None
    backup = tmp / "settings.yaml.bak"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == broken
    data = _load_yaml(settings_file)
    assert data["video"]["frame_interval"] == 0.5
    assert data["video"]["diff_threshold"] == 0.3
    assert data["ocr"]["engine"] == "rapidocr"
    assert data["name_mapping"]["file"] == "map.csv"
    assert data["name_mapping"]["edit_distance_threshold"] == 5


def test_regression_03():
    """
    input: 内容が非 mapping（list）の settings.yaml が存在しダイアログを保存する
    expected: 元ファイルが settings.yaml.bak へ退避された後に dialog 管理セクションのみの新規ファイルが書かれる（データ損失なし・クラッシュなし）
    """
    tmp = Path(tempfile.mkdtemp())
    settings_file = tmp / "settings.yaml"
    settings_file.write_text("- a\n- b\n", encoding="utf-8")
    self = _make_self_from_file(settings_file)
    assert self.config == {}
    ret = self._save_settings()
    assert ret is None
    backup = tmp / "settings.yaml.bak"
    assert backup.exists()
    assert _load_yaml(backup) == ["a", "b"]
    data = _load_yaml(settings_file)
    assert data["video"]["frame_interval"] == 0.5
    assert data["ocr"]["engine"] == "rapidocr"