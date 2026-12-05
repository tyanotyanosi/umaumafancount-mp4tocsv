"""Tk root 生成のテスト共有ヘルパ。

uv 同梱 Python の Tcl/Tk 環境が不安定で、``tk.Tk()`` の生成が断続的に
``TclError``（例: ``ttk/cursors.tcl`` 読込失敗）を送出することがある。
これを要因とする意図しないテスト失敗を避けるため、固定回数リトライする。

既存の各テストファイルがローカルで採用しているリトライ慣例
（5回 / 0.25秒間隔 / 失敗時は ``pytest.skip``）を、多重定義を避けて
1箇所へ集約したもの。実 ``tk.Tk()`` を生成するテストはこちらを使う。
"""

import time
import tkinter as tk

import pytest

_TK_ROOT_MAX_ATTEMPTS = 5
_TK_ROOT_RETRY_INTERVAL_SEC = 0.25


def make_tk_root():
    """withdraw 済みの ``tk.Tk()`` root を生成して返す。

    Tcl 環境が不安定な場合は最大 ``_TK_ROOT_MAX_ATTEMPTS`` 回まで再試行し、
    それでも失敗したらテストをスキップする（``pytest.skip`` を送出）。
    返った root は呼び出し側で ``destroy()`` すること（try/finally 推奨）。
    """
    last_error = None
    for _ in range(_TK_ROOT_MAX_ATTEMPTS):
        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            return root
        except tk.TclError as e:
            last_error = e
            if root is not None:
                try:
                    root.destroy()
                except tk.TclError:
                    pass
            time.sleep(_TK_ROOT_RETRY_INTERVAL_SEC)
    pytest.skip(f"Tcl 環境不安定によりテストをスキップします: {last_error}")