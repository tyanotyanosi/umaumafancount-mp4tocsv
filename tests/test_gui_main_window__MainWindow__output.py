"""Tests for ``gui.main_window.MainWindow._output``.

Specification: docs/00-Architecture/gui_main_window__MainWindow__output.yaml

``MainWindow._output(fmt)`` is the shared implementation behind
``_output_json`` / ``_output_csv``. When held result data exists, it shows
a save-destination dialog and saves the data via the format-specific
writer:

- Step 1: if ``self.result_data`` is falsy (None, empty dict, etc.), set
  the status_label text to "出力データがありません" and return immediately
- Step 2: otherwise, show the save dialog via
  ``ctk.filedialog.asksaveasfilename`` with the format spec's
  title / defaultextension / filetypes
- Step 3: if the dialog's return value is falsy (None or '', i.e. cancel),
  do nothing and return
- Step 4: otherwise, target = Path(戻り値), lazily import the format's
  writer module, and generate the writer with str(target.parent) as
  output_dir
- Step 5: call path = writer.write(self.result_data, target.name), and set
  the status_label text to "{JSON|CSV}出力完了: {path}"

Mock targets: ``ctk.filedialog.asksaveasfilename`` (the modal save dialog,
which requires user interaction) is replaced with ``unittest.mock``. The
lazily-imported writers are the real implementations, and they write the
actual file under ``tmp_path``.

The Tk root is created via ``tests._tk_helper.make_tk_root`` (Tcl
environment instability guard).

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: 'fmt が self._OUTPUT_FORMATS のキーに存在しない'
  behavior: 'spec 取得時に KeyError が呼び出し元へ伝播する（ダイアログは表示されない）'
- condition: 'self.result_data がtruthyで、Writer モジュールのインポート、Writerの生成、または write の呼び出し中に例外が発生'
  behavior: '関数内にtry/exceptはなく、例外は呼び出し元へそのまま伝播する。status_labelのテキストは更新されない'
"""

import json
import tkinter
from unittest.mock import patch

from gui.main_window import MainWindow
from tests._tk_helper import make_tk_root


def _build_window(result_data):
    """Build a MainWindow instance per the spec's inputs/preconditions.

    ``__init__`` is bypassed (``object.__new__``): the spec requires only an
    instance with ``__init__`` completed, ``_setup_ui`` executed, and
    ``self.result_data`` and ``self.status_label`` present. ``status_label``
    is a real tkinter Label hosted on a minimal withdrawn root window.
    """
    root = make_tk_root()
    label = tkinter.Label(root, text="initial status")
    window = object.__new__(MainWindow)
    window.result_data = result_data
    window.status_label = label
    return root, window


def test_edge_01():
    """
    input: self.result_data が None、fmt='json'
    expected: status_labelのテキストが「出力データがありません」に設定され、ダイアログは表示されず、関数はNoneを返して終了する
    """
    root, window = _build_window(None)
    try:
        with patch("tkinter.filedialog.asksaveasfilename") as dialog:
            result = window._output("json")
        assert result is None
        assert window.status_label.cget("text") == "出力データがありません"
        dialog.assert_not_called()
    finally:
        root.destroy()


def test_edge_02():
    """
    input: self.result_data が {}（空dict、falsy）、fmt='csv'
    expected: Noneの場合と同一。status_labelのテキストが「出力データがありません」になり、ダイアログ表示・ファイル書き込みは発生しない
    """
    root, window = _build_window({})
    try:
        with patch("tkinter.filedialog.asksaveasfilename") as dialog:
            result = window._output("csv")
        assert result is None
        assert window.status_label.cget("text") == "出力データがありません"
        dialog.assert_not_called()
    finally:
        root.destroy()


def test_edge_03():
    """
    input: self.result_data が空でないdict、fmt='json'、ユーザーがダイアログでキャンセルし戻り値が ''
    expected: ファイル書き込みも JSONWriter の生成も発生せず、status_labelのテキストは呼び出し前のまま変更されない。関数はNoneを返す
    """
    root, window = _build_window({"count": 42})
    try:
        with patch("tkinter.filedialog.asksaveasfilename", return_value=""), \
                patch("src.output.json_writer.JSONWriter") as writer_cls:
            result = window._output("json")
        assert result is None
        assert window.status_label.cget("text") == "initial status"
        writer_cls.assert_not_called()
    finally:
        root.destroy()


def test_edge_04(tmp_path):
    """
    input: self.result_data が空でないdict、fmt='json'、ユーザーがダイアログで D/out/result.json を選択
    expected: JSONWriter(output_dir=str(Path('D/out/result.json').parent)) が生成され、.write(self.result_data, 'result.json') が呼び出される。status_labelのテキストが「JSON出力完了: {writeの返り値}」になる
    """
    result_data = {"count": 42}
    root, window = _build_window(result_data)
    chosen = str(tmp_path / "result.json")
    try:
        with patch("tkinter.filedialog.asksaveasfilename", return_value=chosen) as dialog:
            result = window._output("json")
        assert result is None
        dialog.assert_called_once()
        output_file = tmp_path / "result.json"
        assert output_file.is_file()
        parsed = json.loads(output_file.read_text(encoding="utf-8"))
        assert parsed == result_data
        status = window.status_label.cget("text")
        assert status.startswith("JSON出力完了: ")
        assert "result.json" in status
    finally:
        root.destroy()


def test_edge_05(tmp_path):
    """
    input: self.result_data が空でないdict、fmt='csv'、ユーザーがダイアログで D/out/result.csv を選択
    expected: CSVWriter(output_dir=str(Path('D/out/result.csv').parent)) が生成され、.write(self.result_data, 'result.csv') が呼び出される。status_labelのテキストが「CSV出力完了: {writeの返り値}」になる
    """
    result_data = {"count": 42}
    root, window = _build_window(result_data)
    chosen = str(tmp_path / "result.csv")
    try:
        with patch("tkinter.filedialog.asksaveasfilename", return_value=chosen) as dialog:
            result = window._output("csv")
        assert result is None
        dialog.assert_called_once()
        output_file = tmp_path / "result.csv"
        assert output_file.is_file()
        content = output_file.read_text(encoding="utf-8")
        assert "count" in content
        status = window.status_label.cget("text")
        assert status.startswith("CSV出力完了: ")
        assert "result.csv" in status
    finally:
        root.destroy()


def test_edge_06():
    """
    input: fmt='json' の保存ダイアログ呼び出し引数
    expected: title='JSON保存先'、defaultextension='.json'、filetypes=[('JSONファイル', '*.json')] でダイアログが表示される
    """
    root, window = _build_window({"count": 42})
    try:
        with patch("tkinter.filedialog.asksaveasfilename", return_value="") as dialog:
            window._output("json")
        dialog.assert_called_once_with(
            title="JSON保存先",
            defaultextension=".json",
            filetypes=[("JSONファイル", "*.json")],
        )
    finally:
        root.destroy()


def test_edge_07():
    """
    input: fmt='csv' の保存ダイアログ呼び出し引数
    expected: title='CSV保存先'、defaultextension='.csv'、filetypes=[('CSVファイル', '*.csv')] でダイアログが表示される
    """
    root, window = _build_window({"count": 42})
    try:
        with patch("tkinter.filedialog.asksaveasfilename", return_value="") as dialog:
            window._output("csv")
        dialog.assert_called_once_with(
            title="CSV保存先",
            defaultextension=".csv",
            filetypes=[("CSVファイル", "*.csv")],
        )
    finally:
        root.destroy()