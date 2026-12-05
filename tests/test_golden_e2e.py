"""ゴールデン回帰テスト (E2E): フル動画で本番パイプラインを走らせ、ファン数の値集合が安定していることを保証する。

- 名前表記は OCR により揺れるため、**ファンカウントの値集合（unique）** のみを比較する。
- 実行時間がかかる（数十秒〜数分）ため `slow` マーカー付き。
- デフォルトではスキップ（オプトイン: 環境変数 ``MOV_E2E=1`` を付けて実行）。
  ゴールデン由来の動画ファイルが無い、または meikiocr が無い環境でも
  自動的にスキップする（``pytest.skip``）。

golden 由来の動画はファイル名で固定（``GOLDEN_VIDEO``）。環境変数
``MOV_E2E_VIDEO`` で別名に上書きできる。ソート先頭の自動選択は
行わない（inputmov に他の mp4 が追加されても golden との突合が
壊れないため）。

実行例::

    MOV_E2E=1 pytest -m slow tests/test_golden_e2e.py -v

ゴールデン由来: e2e_fans_expected.json は 2026-08-23 実行結果から固定。
2026-11-02 に v1.0.0 パイプラインでの一致を確認（32.8 秒で合格）。
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "tests" / "golden"
EXPECTED_FANS = GOLDEN / "e2e_fans_expected.json"
VIDEOS_DIR = ROOT / "inputmov"

# ゴールデン（e2e_fans_expected.json）由来の動画ファイル名（固定）。
# 2026-08-23 のゴールデン生成時点が従来の vids[0]（ソート先頭）として
# 選ばれていた動画と同一。
GOLDEN_VIDEO = "UmamusumePrettyDerby_Jpn 2026-02-15 15-15-34.mp4"

# 本番と同一の条件
SETTINGS_PATH = ROOT / "config" / "settings.yaml"


def _video():
    """ゴールデン由来の動画パスを返す。不在時は pytest.skip する。"""
    name = os.environ.get("MOV_E2E_VIDEO") or GOLDEN_VIDEO
    video = VIDEOS_DIR / name
    if not video.exists():
        pytest.skip(f"ゴールデン由来の動画が存在しない: {video}")
    return video


@pytest.fixture
def golden_fans():
    return json.load(open(EXPECTED_FANS, encoding="utf-8"))["unique_counts"]


@pytest.mark.slow
def test_e2e_fan_counts_match_golden(golden_fans, tmp_path):
    # オプトイン: デフォルトでは実行しない
    if os.environ.get("MOV_E2E") != "1":
        pytest.skip("E2E は MOV_E2E=1 でオプトインして実行します（数十秒〜数分）")

    video = _video()

    pytest.importorskip("meikiocr", reason="meikiocr がインストールされていません")

    from cli.main import process_video, load_settings

    settings = load_settings(str(SETTINGS_PATH))
    out_dir = str(tmp_path / "out")

    # 本番と同一: meiki / 全フレーム + 差分判定 / 名前マッピング無効
    merged = process_video(
        video_path=str(video),
        ocr_engine="meiki",
        interval=0.0,
        use_diff=True,
        output_dir=out_dir,
        settings=settings,
        no_name_mapping=True,
    )

    got = sorted(set(merged.values()))
    expected = sorted(golden_fans)
    assert got == expected, (
        "ファンカウントの値集合がゴールデンと異なる:\n"
        f"  期待 ({len(expected)}): {expected}\n"
        f"  実際 ({len(got)}): {got}\n"
        f"  不足: {sorted(set(expected) - set(got))}\n"
        f"  余分: {sorted(set(got) - set(expected))}"
    )


# --- _video の選択・スキップ挙動の回帰テスト（高速・動画不要） ---


def test_video_skips_when_golden_missing(tmp_path, monkeypatch):
    """ゴールデン由来動画が無い環境では assert ではなく skip になる。"""
    monkeypatch.setattr(sys.modules[__name__], "VIDEOS_DIR", tmp_path)
    monkeypatch.delenv("MOV_E2E_VIDEO", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _video()


def test_video_selects_golden_not_sort_first(tmp_path, monkeypatch):
    """ソート順で先行する別 mp4 があってもゴールデン由来の動画を選ぶ。"""
    (tmp_path / "AAA_other.mp4").write_bytes(b"x")
    (tmp_path / GOLDEN_VIDEO).write_bytes(b"x")
    monkeypatch.setattr(sys.modules[__name__], "VIDEOS_DIR", tmp_path)
    monkeypatch.delenv("MOV_E2E_VIDEO", raising=False)
    assert _video().name == GOLDEN_VIDEO


def test_video_env_override(tmp_path, monkeypatch):
    """MOV_E2E_VIDEO でゴールデン動画名を上書きできる。"""
    (tmp_path / "custom.mp4").write_bytes(b"x")
    monkeypatch.setattr(sys.modules[__name__], "VIDEOS_DIR", tmp_path)
    monkeypatch.setenv("MOV_E2E_VIDEO", "custom.mp4")
    assert _video().name == "custom.mp4"

