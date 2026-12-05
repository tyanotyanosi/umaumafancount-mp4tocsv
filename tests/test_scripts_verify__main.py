"""Tests for ``scripts.verify.main``.

Specification: docs/00-Architecture/scripts_verify__main.yaml

``main`` parses the CLI, runs the unit/golden (and with ``--e2e`` the
e2e) layers via ``run_layer``, prints a verification summary and
returns 0 when every layer passed, 1 otherwise:

- argparse with the single option ``--e2e`` (action=store_true)
- ``layers = [run_layer("unit", ["-q", "-m", "not slow"], {}),
  run_layer("golden", ["-q", "tests/test_golden_detection.py"], {})]``
- with ``--e2e``: append ``run_layer("e2e",
  ["-q", "tests/test_golden_e2e.py"], {"MOV_E2E": "1"})``; otherwise
  append the fixed not-run entry
  ``{"name": "e2e", "ok": True, "seconds": 0.0,
  "summary": "未実行 (--e2e で有効化)"}``
- print the summary header and one line per layer (e2e line shows
  SKIP when ``--e2e`` is absent)
- ``result = all(layer["ok"])``; print the RESULT line; return
  ``0 if result else 1``

Mocked / stand-in dependencies (per the test-generation rules):
- ``scripts.verify.run_layer`` is patched with a recording fake that
  returns scripted ``{"name", "ok", "seconds", "summary"}`` dicts
  (no pytest subprocess is launched)
- ``sys.argv`` is patched for argparse

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: 未知のコマンドラインオプション
  behavior: argparse がエラーを標準エラーに出して SystemExit(2)。
- condition: run_layer からの例外（OSError 等）
  behavior: 捕捉されずそのまま伝播する（main 内に try/except なし）。
"""

from unittest import mock

import pytest

import scripts.verify as m
from scripts.verify import main


def _fake_run_layer(ok_map, calls):
    """Patch scripts.verify.run_layer; record (name, argv, env_extra)."""
    def fake(name, argv, env_extra):
        calls.append((name, argv, env_extra))
        return {"name": name, "ok": ok_map[name], "seconds": 1.0,
                "summary": f"{name} summary"}

    return mock.patch("scripts.verify.run_layer", side_effect=fake)


def _all_ok():
    return {"unit": True, "golden": True, "e2e": True}


def test_edge_01(capsys):
    """
    input: '--e2e 無し、unit/golden とも ok=True の戻り値を返す mock'
    expected: '返り値 0。run_layer は 2 回呼ばれ、標準出力に "e2e: SKIP" 行と "RESULT: PASS" 行が出る。'
    """
    calls = []
    with mock.patch("sys.argv", ["verify.py"]), \
         _fake_run_layer(_all_ok(), calls):
        code = main()
    assert code == 0
    assert len(calls) == 2
    out = capsys.readouterr().out
    assert "e2e: SKIP" in out
    assert "未実行 (--e2e で有効化)" in out
    assert "RESULT: PASS" in out


def test_edge_02(capsys):
    """
    input: '--e2e 無し、unit が ok=False'
    expected: '返り値 1。"unit: FAIL" 行と "RESULT: FAIL" 行が出る。golden も実行される（短絡しない）。'
    """
    ok_map = {"unit": False, "golden": True, "e2e": True}
    calls = []
    with mock.patch("sys.argv", ["verify.py"]), \
         _fake_run_layer(ok_map, calls):
        code = main()
    assert code == 1
    assert len(calls) == 2
    out = capsys.readouterr().out
    assert "unit: FAIL" in out
    assert "RESULT: FAIL" in out


def test_edge_03(capsys):
    """
    input: '--e2e 無し、golden だけが ok=False'
    expected: '返り値 1 で "RESULT: FAIL"。'
    """
    ok_map = {"unit": True, "golden": False, "e2e": True}
    calls = []
    with mock.patch("sys.argv", ["verify.py"]), \
         _fake_run_layer(ok_map, calls):
        code = main()
    assert code == 1
    out = capsys.readouterr().out
    assert "golden: FAIL" in out
    assert "RESULT: FAIL" in out


def test_edge_04(capsys):
    """
    input: '--e2e あり、全層 ok=True'
    expected: '返り値 0。run_layer は 3 回で 3 回目の引数は name="e2e"、argv=["-q", "tests/test_golden_e2e.py"]、env_extra={"MOV_E2E": "1"}。"e2e: PASS" 行が出る。'
    """
    calls = []
    with mock.patch("sys.argv", ["verify.py", "--e2e"]), \
         _fake_run_layer(_all_ok(), calls):
        code = main()
    assert code == 0
    assert len(calls) == 3
    assert calls[2] == ("e2e", ["-q", "tests/test_golden_e2e.py"],
                        {"MOV_E2E": "1"})
    out = capsys.readouterr().out
    assert "e2e: PASS" in out
    assert "SKIP" not in out
    assert "RESULT: PASS" in out


def test_edge_05(capsys):
    """
    input: '--e2e あり、e2e 層だけが ok=False'
    expected: '返り値 1 で "RESULT: FAIL"（unit/golden は PASS のまま表示される）。'
    """
    ok_map = {"unit": True, "golden": True, "e2e": False}
    calls = []
    with mock.patch("sys.argv", ["verify.py", "--e2e"]), \
         _fake_run_layer(ok_map, calls):
        code = main()
    assert code == 1
    out = capsys.readouterr().out
    assert "e2e: FAIL" in out
    assert "unit: PASS" in out
    assert "golden: PASS" in out
    assert "RESULT: FAIL" in out


def test_edge_06(capsys):
    """
    input: '未知のオプション --foo'
    expected: 'argparse が SystemExit(2) を送出し、run_layer は 1 回も呼ばれない。'
    """
    calls = []
    with mock.patch("sys.argv", ["verify.py", "--foo"]), \
         _fake_run_layer(_all_ok(), calls):
        with pytest.raises(SystemExit) as excinfo:
            main()
    assert excinfo.value.code == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "unrecognized arguments: --foo" in err


def test_edge_07(capsys):
    """
    input: '--e2e 無しで run_layer の呼び出し引数を記録'
    expected: '1 番目の呼び出しは ("unit", ["-q", "-m", "not slow"], {})、2 番目は ("golden", ["-q", "tests/test_golden_detection.py"], {})。'
    """
    calls = []
    with mock.patch("sys.argv", ["verify.py"]), \
         _fake_run_layer(_all_ok(), calls):
        main()
    assert calls[0] == ("unit", ["-q", "-m", "not slow"], {})
    assert calls[1] == ("golden", ["-q", "tests/test_golden_detection.py"],
                        {})
