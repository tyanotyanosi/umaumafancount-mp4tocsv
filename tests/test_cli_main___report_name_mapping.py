"""Tests for ``cli.main._report_name_mapping``.

Specification: docs/00-Architecture/cli_main___report_name_mapping.yaml

``_report_name_mapping`` prints the post-mapping report for a non-None
``NameMapper``:

- each ``mapper.warnings`` entry as 「  警告（近似一致）: {warning}」
- if ``mapper.unmapped_names`` is truthy, the deduplicated sorted names
  as 「未マッピングの検知: {n} 件（unmapped_action='...'、集計には含めず）」
  followed by one 「  - {name}」 line per name

Mocked / stand-in dependencies (per the test-generation rules):
``mapper`` is a ``MagicMock`` stand-in with ``warnings`` /
``unmapped_names`` / ``unmapped_action`` attributes set.

``errors`` section of the spec (documented here only, NOT tested, per the
test-generation rules):

- condition: "mapper が warnings / unmapped_names / unmapped_action 属性を持たない"
  behavior: "AttributeError が本関数で捕捉されず呼び出し側（process_video の try 節）へ伝播する"
"""

from unittest import mock

from cli.main import _report_name_mapping


def _mapper(warnings=(), unmapped=(), action="suggest"):
    """Create a NameMapper stand-in with the given attributes."""
    m = mock.MagicMock(name="mapper")
    m.warnings = list(warnings)
    m.unmapped_names = list(unmapped)
    m.unmapped_action = action
    return m


def test_edge_01(capsys):
    """
    input: mapper.warnings=[] かつ mapper.unmapped_names=[]
    expected: 何も出力されない
    """
    _report_name_mapping(_mapper())
    assert capsys.readouterr().out == ""


def test_edge_02(capsys):
    """
    input: mapper.warnings=["AとBが近似"]、mapper.unmapped_names=[]
    expected: 「  警告（近似一致）: AとBが近似」の1行のみ出力される
    """
    _report_name_mapping(_mapper(warnings=["AとBが近似"]))
    out = capsys.readouterr().out
    assert "  警告（近似一致）: AとBが近似" in out
    assert "未マッピングの検知" not in out


def test_edge_03(capsys):
    """
    input: mapper.unmapped_names=["Zenno", "Maruzensky", "Zenno"]（重複あり）
    expected: 重複除去・ソート後の2件として「未マッピングの検知: 2 件（...）」が出力され、「  - Maruzensky」「  - Zenno」の順で出力される
    """
    _report_name_mapping(_mapper(unmapped=["Zenno", "Maruzensky", "Zenno"],
                                 action="suggest"))
    out = capsys.readouterr().out
    assert "未マッピングの検知: 2 件（unmapped_action='suggest'、集計には含めず）" in out
    assert "  - Maruzensky" in out
    assert "  - Zenno" in out
    assert out.index("  - Maruzensky") < out.index("  - Zenno")


def test_edge_04(capsys):
    """
    input: mapper.unmapped_names=[]（空リスト）だが warnings は空でない
    expected: warnings の行のみ出力され、「未マッピングの検知」行は出力されない
    """
    _report_name_mapping(_mapper(warnings=["w1"], unmapped=[]))
    out = capsys.readouterr().out
    assert "警告（近似一致）: w1" in out
    assert "未マッピングの検知" not in out