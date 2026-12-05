"""単一検証ハネス: 検証ゲート 3 層を機械判定（終了码 0=全層通過 / 1=いずれか失敗）する。

使い方:
    python scripts/verify.py           # 層1 unit（高速テスト全件）+ 層2 golden（検出完全一致）
    python scripts/verify.py --e2e     # 層3 E2E を追加（MOV_E2E=1。実動画が必要・約35秒）

層の構成（bug-review skill の検証ゲートと対応）:
    1. unit  : pytest -q -m "not slow"          — 全ユニットテスト（E2E を除く全件）
    2. golden: pytest -q tests/test_golden_detection.py — 9 フレームの検出ボックス完全一致
    3. e2e   : MOV_E2E=1 pytest -q tests/test_golden_e2e.py — 実動画でファン数値集合完全一致

各層は subprocess で pytest を起動し、終了码を合否判定に使う（出力の自己申告に依存しない）。
例外的に e2e 層のみ、サマリーに skipped を含む場合（動画/モデル欠で実実行されなかった場合）は終了码が 0 でも FAIL とする（--e2e 明示時の誤 PASS を防ぐ）。
層ごとの timeout（TIMEOUTS）を設け、タイムアウト時は該当層を FAIL として扱う（ハングによる無期限停止を防ぐ）。
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SUMMARY_RE = re.compile(r"(\d+ (?:passed|failed|error|no tests ran)[^\n]*)")
# e2e 層の skip 検出用。pytest のサマリー行（"1 skipped, 3 passed in ..." 等）
# に現れる "<N> skipped" を拾う。SUMMARY_RE は "skipped" を拾わないため別検出。
SKIPPED_RE = re.compile(r"(\d+ skipped\b)")

# 層ごとのサブプロセス timeout（秒）。ハング時にゲートが無期限停止するのを防ぐ。
# タイムアウト後は該当層を FAIL（サマリーに「timeout」と表示）として扱う。
TIMEOUTS = {"unit": 300, "golden": 300, "e2e": 900}
DEFAULT_TIMEOUT = 900


def run_layer(name: str, argv: list, env_extra: dict) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **env_extra)
    cmd = [sys.executable, "-m", "pytest"] + argv
    timeout = TIMEOUTS.get(name, DEFAULT_TIMEOUT)
    print(f"[{name}] $ {' '.join(argv)}")
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        summary = f"timeout ({timeout}秒超過)"
        print(f"[{name}] FAIL ({elapsed:.1f}s): {summary}")
        return {"name": name, "ok": False, "seconds": round(elapsed, 1),
                "summary": summary}
    elapsed = time.monotonic() - t0
    output = (proc.stdout or "") + (proc.stderr or "")
    matches = SUMMARY_RE.findall(output)
    summary = matches[-1] if matches else "(サマリー行が見つかりません)"
    ok = proc.returncode == 0
    # e2e 層のみ厳格化: skipped を含む＝実 e2e が動画/モデル欠で未実行 → FAIL。
    # pytest 直接実行時の robust（不在時 skip）は変えない（verify.py --e2e のみ）。
    if ok and name == "e2e":
        skipped = SKIPPED_RE.search(output)
        if skipped:
            ok = False
            summary = f"{summary}（{skipped.group(1)}: e2e スキップ＝動画/モデル欠で未実行）"
    print(f"[{name}] {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s): {summary}")
    if not ok:
        tail = output.splitlines()[-40:]
        print(f"[{name}] 出力末尾:")
        for line in tail:
            print(f"  | {line}")
    return {"name": name, "ok": ok, "seconds": round(elapsed, 1), "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="検証ゲート 3 層の機械判定")
    parser.add_argument("--e2e", action="store_true", help="層3 E2E (MOV_E2E=1) を実行する")
    args = parser.parse_args()

    layers = [
        run_layer("unit", ["-q", "-m", "not slow"], {}),
        run_layer("golden", ["-q", "tests/test_golden_detection.py"], {}),
    ]
    if args.e2e:
        layers.append(
            run_layer("e2e", ["-q", "tests/test_golden_e2e.py"], {"MOV_E2E": "1"})
        )
    else:
        layers.append({"name": "e2e", "ok": True, "seconds": 0.0, "summary": "未実行 (--e2e で有効化)"})

    print("\n---- 検証サマリー ----")
    for layer in layers:
        status = "PASS" if layer["ok"] else "FAIL"
        if layer["name"] == "e2e" and not args.e2e:
            status = "SKIP"
        print(f"{layer['name']:>7}: {status}  ({layer['seconds']}s) {layer['summary']}")

    result = all(layer["ok"] for layer in layers)
    print(f"RESULT: {'PASS' if result else 'FAIL'}")
    return 0 if result else 1


if __name__ == "__main__":
    raise SystemExit(main())
