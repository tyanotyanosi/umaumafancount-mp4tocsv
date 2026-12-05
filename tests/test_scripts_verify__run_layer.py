"""Tests for ``scripts.verify.run_layer``.

Specification: docs/00-Architecture/scripts_verify__run_layer.yaml

``run_layer`` launches pytest as a subprocess for one verification
layer and returns a structured dict (pass/fail is judged only by the
subprocess exit code):

- ``env = dict(os.environ, PYTHONIOENCODING="utf-8", **env_extra)``
- ``cmd = [sys.executable, "-m", "pytest"] + argv``
- print「[name] $ <argv を空白連結>」
- ``subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
  text=True, encoding="utf-8", errors="replace", timeout=TIMEOUTS.get(name,
  DEFAULT_TIMEOUT))`` timed with ``time.monotonic``; on
  ``subprocess.TimeoutExpired`` returns ``ok=False`` with a summary
  containing「timeout」instead of propagating
- ``output = (proc.stdout or "") + (proc.stderr or "")``
- summary = last SUMMARY_RE match, else「(サマリー行が見つかりません)」
- ``ok = (proc.returncode == 0)``; print the PASS/FAIL line
- on failure only, print「[name] 出力末尾:」and the last 40 output
  lines prefixed with "  | "
- return ``{"name", "ok", "seconds": round(elapsed, 1), "summary"}``

Mocked / stand-in dependencies (per the test-generation rules):
- ``scripts.verify.subprocess.run`` is patched with a fake that returns
  a scripted ``SimpleNamespace(returncode, stdout, stderr)`` and
  records ``(cmd, kwargs)``
- ``scripts.verify.time.monotonic`` is patched with a scripted sequence
  (no real wall-clock timing)

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: sys.executable で pytest が実行できない（ModuleNotFoundError 等）
  behavior: サブプロセスの終了码が 0 以外になるだけで、run_layer 自体は例外を上げず ok=False で返る。
- condition: サブプロセスが timeout（TIMEOUTS.get(name, DEFAULT_TIMEOUT)）内に
  終了しない（テストハング）
  behavior: subprocess.TimeoutExpired を捕捉し ok=False・summary に「timeout」
  を含む文字列で返る（回帰テストで検証）。
- condition: subprocess.run 自体が OSError 等を送出（実行ファイル不在等）
  behavior: 例外がそのまま伝播する（run_layer 内に捕捉・リトライなし）。
"""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import scripts.verify as m
from scripts.verify import run_layer


def _fake_run(proc, calls):
    """Patch scripts.verify.subprocess.run; record (cmd, kwargs) calls."""
    def fake(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return proc

    return mock.patch("scripts.verify.subprocess.run", side_effect=fake)


def _proc(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_edge_01(capsys):
    """
    input: 'returncode 0、stdout に "803 passed, 1 deselected in 10.85s" を含む出力'
    expected: '返り値 ok == True かつ summary == "803 passed, 1 deselected in 10.85s"。標準出力にはコマンド行と PASS 行の 2 行のみ（出力末尾ブロックなし）。'
    """
    proc = _proc(0, "====\n803 passed, 1 deselected in 10.85s\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("unit", ["-q", "-m", "not slow"], {})
    assert result["name"] == "unit"
    assert result["ok"] is True
    assert result["summary"] == "803 passed, 1 deselected in 10.85s"
    assert isinstance(result["seconds"], float)
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines[0] == "[unit] $ -q -m not slow"
    assert out_lines[1].startswith("[unit] PASS (")
    assert out_lines[1].endswith(": 803 passed, 1 deselected in 10.85s")
    assert len(out_lines) == 2
    assert "出力末尾" not in out_lines[1]


def test_edge_02(capsys):
    """
    input: 'returncode 1、出力に "792 passed in 1.00s" と "1 failed, 792 passed in 2.00s" の 2 サマリー行'
    expected: 'ok == False で summary は最後のマッチ "1 failed, 792 passed in 2.00s"。'
    """
    proc = _proc(1, "792 passed in 1.00s\n1 failed, 792 passed in 2.00s\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("golden", ["-q", "tests/test_golden_detection.py"], {})
    assert result["ok"] is False
    assert result["summary"] == "1 failed, 792 passed in 2.00s"
    out = capsys.readouterr().out
    assert "[golden] FAIL (" in out


def test_edge_03(capsys):
    """
    input: 'returncode 0、出力にサマリー行が無い（"no summary here" のみ）'
    expected: 'summary == "(サマリー行が見つかりません)" で ok == True。'
    """
    proc = _proc(0, "no summary here\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("unit", ["-q"], {})
    assert result["ok"] is True
    assert result["summary"] == "(サマリー行が見つかりません)"


def test_edge_04(capsys):
    """
    input: 'env_extra={"MOV_E2E": "1"}'
    expected: 'subprocess.run に渡る env は PYTHONIOENCODING=utf-8 と MOV_E2E=1 を含み、os.environ の既存キーも継承している。'
    """
    proc = _proc(0, "1 passed in 0.10s\n")
    calls = []
    with _fake_run(proc, calls):
        run_layer("e2e", ["-q", "tests/test_golden_e2e.py"], {"MOV_E2E": "1"})
    _, kwargs = calls[0]
    env = kwargs["env"]
    assert env["MOV_E2E"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    for key, value in os.environ.items():
        if key not in ("PYTHONIOENCODING", "MOV_E2E"):
            assert env[key] == value


def test_edge_05(capsys):
    """
    input: 'proc.stdout が None で proc.stderr も None'
    expected: 'output は空文字列として扱われ summary == "(サマリー行が見つかりません)"。例外は出ない。'
    """
    proc = _proc(0, None, None)
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("unit", ["-q"], {})
    assert result["ok"] is True
    assert result["summary"] == "(サマリー行が見つかりません)"


def test_edge_06(capsys):
    """
    input: 'returncode 1、出力が 45 行'
    expected: '"  | " プレフィックス付きで最後の 40 行だけが print され、先頭 5 行は出力されない。'
    """
    lines = [f"L{i:02d}" for i in range(1, 46)]
    proc = _proc(1, "\n".join(lines) + "\n")
    calls = []
    with _fake_run(proc, calls):
        run_layer("unit", ["-q"], {})
    out = capsys.readouterr().out
    out_lines = out.splitlines()
    tail = [ln for ln in out_lines if ln.startswith("  | ")]
    assert len(tail) == 40
    assert tail[0] == "  | L06"
    assert tail[-1] == "  | L45"
    assert "  | L05" not in out
    assert "[unit] 出力末尾:" in out_lines


def test_edge_07(capsys):
    """
    input: 'time.monotonic() が 0.0, 1.234 の順で返る'
    expected: 'seconds == 1.2（0.1 秒丸め）。'
    """
    proc = _proc(0, "1 passed in 0.10s\n")
    calls = []
    with mock.patch("scripts.verify.time.monotonic",
                    side_effect=[0.0, 1.234]), _fake_run(proc, calls):
        result = run_layer("unit", ["-q"], {})
    assert result["seconds"] == 1.2
    out = capsys.readouterr().out
    assert "[unit] PASS (1.2s): 1 passed in 0.10s" in out


def test_edge_08(capsys):
    """
    input: 'argv=["-q", "-m", "not slow"]'
    expected: 'subprocess.run の cmd は [sys.executable, "-m", "pytest", "-q", "-m", "not slow"]、cwd は str(ROOT)。'
    """
    proc = _proc(0, "803 passed in 10.00s\n")
    calls = []
    with _fake_run(proc, calls):
        run_layer("unit", ["-q", "-m", "not slow"], {})
    cmd, kwargs = calls[0]
    assert cmd == [sys.executable, "-m", "pytest", "-q", "-m", "not slow"]
    assert kwargs["cwd"] == str(m.ROOT)
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"


def test_timeout_regression(capsys):
    """
    input: 'subprocess.run が subprocess.TimeoutExpired を送出する（子プロセスがハングし層 timeout を超過）'
    expected: '例外は伝播せず ok == False、summary == "timeout (300秒超過)"（name="unit" は TIMEOUTS["unit"]=300）、subprocess.run には timeout=300 が渡る。出力に FAIL 行が出る。'
    """
    kwargs_list = []

    def fake(cmd, **kwargs):
        kwargs_list.append(kwargs)
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=m.TIMEOUTS["unit"])

    with mock.patch("scripts.verify.subprocess.run", side_effect=fake):
        result = run_layer("unit", ["-q", "-m", "not slow"], {})
    assert result["ok"] is False
    assert result["summary"] == "timeout (300秒超過)"
    assert kwargs_list[0]["timeout"] == 300
    out = capsys.readouterr().out
    assert "[unit] FAIL (" in out
    assert "timeout" in out


def test_e2e_skipped_summary_fails(capsys):
    """e2e 層: returncode 0 だがサマリーに skipped を含む → FAIL（動画/モデル欠で未実行）。"""
    proc = _proc(0, "1 skipped, 3 passed in 2.00s\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("e2e", ["-q", "tests/test_golden_e2e.py"],
                           {"MOV_E2E": "1"})
    assert result["ok"] is False
    assert "1 skipped" in result["summary"]
    out = capsys.readouterr().out
    assert "[e2e] FAIL (" in out
    assert "出力末尾" in out


def test_e2e_no_skipped_passes(capsys):
    """e2e 層: skipped を含まない正常系 → PASS（従来挙動の不変確認）。"""
    proc = _proc(0, "3 passed in 2.00s\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("e2e", ["-q", "tests/test_golden_e2e.py"],
                           {"MOV_E2E": "1"})
    assert result["ok"] is True
    assert result["summary"] == "3 passed in 2.00s"
    out = capsys.readouterr().out
    assert "[e2e] PASS (" in out


def test_unit_skipped_still_passes(capsys):
    """unit 層: skipped を含んでも FAIL 化しない（厳格化は e2e 層のみ）。"""
    proc = _proc(0, "5 skipped in 1.00s\n")
    calls = []
    with _fake_run(proc, calls):
        result = run_layer("unit", ["-q", "-m", "not slow"], {})
    assert result["ok"] is True
    out = capsys.readouterr().out
    assert "[unit] PASS (" in out
