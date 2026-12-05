"""設定ファイル読み込みの集約（CLI / GUI 共通）。"""

import logging
from pathlib import Path

import yaml

from src.utils.app_paths import data_path


def load_settings(settings_path: str | None = None) -> dict:
    """設定ファイルを読み込み。

    ファイルが存在しない / 空 / 不正な YAML / 非 UTF-8 エンコーディング /
    マッピング以外（list 等）の場合は空 dict を返す
    （全設定はデフォルト値で動くため、クラッシュせずに続行する）。

    ``settings_path`` 未指定時は exe 対応パス解決（app_paths.data_path）で
    ``config/settings.yaml`` を探す（exe 同置 → _internal 同梱の順）。
    """
    p = Path(settings_path) if settings_path else data_path("config/settings.yaml")
    if not p.exists():
        logging.getLogger(__name__).warning(
            "設定ファイルが見つかりません: %s（デフォルト値を使用）", p)
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            result = yaml.safe_load(f) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        logging.getLogger(__name__).warning(
            "設定ファイルの読み込みに失敗しました: %s（デフォルト値を使用）: %s", p, e)
        return {}
    if not isinstance(result, dict):
        logging.getLogger(__name__).warning(
            "設定ファイルの形式が不正です（マッピングである必要があります）: %s（デフォルト値を使用）", p)
        return {}
    return result