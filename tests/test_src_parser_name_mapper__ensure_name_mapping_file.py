"""Tests for ``src.parser.name_mapper.ensure_name_mapping_file``.

Specification: docs/00-Architecture/src_parser_name_mapper__ensure_name_mapping_file.yaml

``ensure_name_mapping_file`` creates the mapping definition file from
the default template (empty mapping) only when it does not exist, and
returns the path:

- ``p = Path(path)``
- if not ``p.exists()``: ``p.parent.mkdir(parents=True, exist_ok=True)``;
  write ``json.dump({"user_names": {}, "raw_to_user": {}}, f,
  ensure_ascii=False, indent=2)`` (encoding utf-8); record
  ``logger.info("マッピング定義ファイルを作成しました: %s", p)``
- when the file exists: nothing is written; return ``p``

Mocked / stand-in dependencies (per the test-generation rules):
- none needed (real files under pytest ``tmp_path``)
- ``caplog`` captures the ``src.parser.name_mapper`` logger records

``errors`` section of the spec (documented here only, NOT tested, per
the test-generation rules):

- condition: 親ディレクトリが作成できない（権限不足等）
  behavior: mkdir からの OSError 等が伝播する。
- condition: ファイルは存在するが書き込み不能
  behavior: 書き込み試みないため例外は出ない（exists 分岐）。
"""

import json
import logging

from src.parser.name_mapper import ensure_name_mapping_file


def test_edge_01(tmp_path):
    """
    input: '未存在の path（tmp 直下）'
    expected: 'ファイルが作成され、json.load 結果 == {"user_names": {}, "raw_to_user": {}}。返り値 == Path(path)。'
    """
    p = tmp_path / "map.json"
    result = ensure_name_mapping_file(p)
    assert result == p
    assert p.exists()
    assert json.loads(p.read_text(encoding="utf-8")) == {
        "user_names": {},
        "raw_to_user": {},
    }


def test_edge_02(tmp_path):
    """
    input: '既存ファイル（内容 "SENTINEL"）'
    expected: '内容は "SENTINEL" のまま（上書きされない）。返り値は Path。'
    """
    p = tmp_path / "map.json"
    p.write_text("SENTINEL", encoding="utf-8")
    result = ensure_name_mapping_file(p)
    assert result == p
    assert p.read_text(encoding="utf-8") == "SENTINEL"


def test_edge_03(tmp_path):
    """
    input: '親ディレクトリ未作成の path（tmp/"a/b/c.json"）'
    expected: '親ディレクトリが自動作成され、ファイルが作成される。'
    """
    p = tmp_path / "a" / "b" / "c.json"
    result = ensure_name_mapping_file(p)
    assert result == p
    assert p.parent.is_dir()
    assert p.exists()


def test_edge_04(tmp_path):
    """
    input: 'path に str を渡す（Path ではない）'
    expected: '返り値は Path インスタンス（str は Path() で変換される）。'
    """
    p = tmp_path / "map.json"
    result = ensure_name_mapping_file(str(p))
    assert isinstance(result, type(p))
    assert result == p


def test_edge_05(tmp_path):
    """
    input: 'サイズ 0 の既存ファイル'
    expected: 'exists() が真なので再作成されず、内容は空のまま。'
    """
    p = tmp_path / "map.json"
    p.write_bytes(b"")
    result = ensure_name_mapping_file(p)
    assert result == p
    assert p.read_bytes() == b""


def test_edge_06(tmp_path, caplog):
    """
    input: 'caplog INFO 有効で未存在 / 既存の 2 ケース'
    expected: '未存在時のみ "マッピング定義ファイルを作成しました" の INFO レコードが出る。既存時はレコードなし。'
    """
    p = tmp_path / "map.json"
    with caplog.at_level(logging.INFO, logger="src.parser.name_mapper"):
        ensure_name_mapping_file(p)
        assert any(
            "マッピング定義ファイルを作成しました" in r.message
            for r in caplog.records
        )
        caplog.clear()
        ensure_name_mapping_file(p)
        assert not any(
            "マッピング定義ファイルを作成しました" in r.message
            for r in caplog.records
        )
