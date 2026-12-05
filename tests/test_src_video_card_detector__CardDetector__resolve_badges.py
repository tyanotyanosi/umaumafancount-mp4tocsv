"""Tests for ``src.video.card_detector.CardDetector._resolve_badges``.

仕様書: docs/00-Architecture/src_video_card_detector__CardDetector__resolve_badges.yaml

signature: ``def _resolve_badges(self, gray, fw: int, fh: int) -> tuple``

``_resolve_badges`` は detect からの「スケール決定〜バッジ検出」担当で、
(multi_scale が False なら単一スケール検出、キャッシュ再利用、粗→精または
多解像度検出、フルスウィープフォールバック、単一スケール最終フォールバック)
を統合し ``(badges, s)`` の 2 要素 tuple を返す。

スケール探索経路でのみ self._scale / _scale_fw / _scale_fh を更新する。

cv2 / ファイル I/O に依存する共闘者（_detect_badges / _detect_at_scale /
_estimate_scale_prior / _detect_coarse / _refine_fine /
_detect_badges_multiscale）は unittest.mock.Mock で置き換え、
分岐のオーケストレーションとキャッシュ更新の挙動を検証する。
numpy（np.arange / np.round）はフルスウィープ集合 S_full の生成にのみ使い、
決定論的なのでモックしない。

``errors`` セクション（テスト対象外・文書化のみ）:

- condition: gray が cv2.matchTemplate の有効な入力でない
  behavior: cv2.matchTemplate / cv2.resize 由来の例外（cv2.error 等）が送出される（捕捉せず伝播）
"""

from unittest.mock import Mock

from src.video.card_detector import CardDetector


def _make_detector() -> CardDetector:
    """__init__ を実行せずに bare インスタンスを生成する。

    _resolve_badges はテンプレート画像を直接読まない（共闘者経由）ため、
    object.__new__ 経由のインスタンスにテストが必要とする属性のみ設定する。
    """
    return CardDetector.__new__(CardDetector)


def test_edge_01():
    """edge_case:
    input: multi_scale=False。mock: _detect_badges は [(10, 20, 124, 37, 'member')] を返す
    expected: ([badge], 1.0) を返し、他のスケール探索は呼ばれず、キャッシュは変更されない
    """
    detector = _make_detector()
    detector.multi_scale = False
    detector.scale_cache = True
    detector._scale = 1.2
    detector._scale_fw = 200
    detector._scale_fh = 100
    detector._detect_badges = Mock(return_value=[(10, 20, 124, 37, "member")])
    detector._detect_at_scale = Mock()
    detector._estimate_scale_prior = Mock()
    detector._detect_coarse = Mock()
    detector._refine_fine = Mock()
    detector._detect_badges_multiscale = Mock()

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 124, 37, "member")]
    assert s == 1.0
    detector._detect_badges.assert_called_once_with(gray)
    detector._detect_at_scale.assert_not_called()
    detector._estimate_scale_prior.assert_not_called()
    detector._detect_coarse.assert_not_called()
    detector._refine_fine.assert_not_called()
    detector._detect_badges_multiscale.assert_not_called()
    assert detector._scale == 1.2
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100


def test_edge_02():
    """edge_case:
    input: multi_scale=True、scale_cache=True、self._scale=1.2、_scale_fw=200、_scale_fh=100、fw=200、fh=100（キャッシュ一致）。mock: _detect_at_scale(gray, 1.2) は [(10, 20, 148, 44, 'member')] を返す
    expected: (badges, 1.2) を返し、スケール探索は呼ばれず、キャッシュは変更されない
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector._scale = 1.2
    detector._scale_fw = 200
    detector._scale_fh = 100
    detector._detect_at_scale = Mock(return_value=[(10, 20, 148, 44, "member")])
    detector._detect_badges = Mock()
    detector._estimate_scale_prior = Mock()
    detector._detect_coarse = Mock()
    detector._refine_fine = Mock()
    detector._detect_badges_multiscale = Mock()

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 148, 44, "member")]
    assert s == 1.2
    detector._detect_at_scale.assert_called_once_with(gray, 1.2)
    detector._detect_badges.assert_not_called()
    detector._estimate_scale_prior.assert_not_called()
    detector._detect_coarse.assert_not_called()
    detector._refine_fine.assert_not_called()
    detector._detect_badges_multiscale.assert_not_called()
    assert detector._scale == 1.2
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100


def test_edge_03():
    """edge_case:
    input: multi_scale=True、scale_cache=True、self._scale=1.2、_scale_fw=300、_scale_fh=100、fw=200、fh=100（キャッシュ幅不一致）、coarse_to_fine=True。mock: _estimate_scale_prior(200) は (1.0, [0.9, 1.0, 1.1])、_detect_coarse は []、_detect_badges_multiscale(gray, [0.9, 1.0, 1.1], 1.0) は ([(10, 20, 124, 37, 'member')], 1.05) を返す
    expected: スケール探索経通り (([(10, 20, 124, 37, 'member')], 1.05)) を返し、self._scale=1.05、_scale_fw=200、_scale_fh=100 に更新される
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector.coarse_to_fine = True
    detector.scale_step = 0.05
    detector._scale = 1.2
    detector._scale_fw = 300
    detector._scale_fh = 100
    detector._estimate_scale_prior = Mock(return_value=(1.0, [0.9, 1.0, 1.1]))
    detector._detect_coarse = Mock(return_value=[])
    detector._refine_fine = Mock()
    detector._detect_badges_multiscale = Mock(
        return_value=([(10, 20, 124, 37, "member")], 1.05)
    )
    detector._detect_at_scale = Mock()
    detector._detect_badges = Mock()

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 124, 37, "member")]
    assert s == 1.05
    detector._estimate_scale_prior.assert_called_once_with(200)
    detector._detect_coarse.assert_called_once_with(gray, [0.9, 1.0, 1.1], 1.0)
    # 限定スケール集合で検出済みなので、フルスウィープは行われない
    detector._detect_badges_multiscale.assert_called_once_with(
        gray, [0.9, 1.0, 1.1], 1.0
    )
    detector._refine_fine.assert_not_called()
    detector._detect_badges.assert_not_called()
    assert detector._scale == 1.05
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100


def test_edge_04():
    """edge_case:
    input: multi_scale=True、self._scale=None（初回）、coarse_to_fine=True。mock: _estimate_scale_prior(200) は (1.0, [0.9, 1.0, 1.1])、_detect_coarse は [(10, 20, 30, 12)]（非空）、_refine_fine(gray, [(10, 20, 30, 12)], [0.9, 1.0, 1.1], 1.0) は ([(10, 20, 30, 12, 'member')], 1.05) を返す
    expected: approx が非空のため _refine_fine が使われ (([(10, 20, 30, 12, 'member')], 1.05)) を返し、_detect_badges_multiscale は呼ばれず、self._scale=1.05 に更新される
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector.coarse_to_fine = True
    detector.scale_step = 0.05
    detector._scale = None
    detector._scale_fw = None
    detector._scale_fh = None
    detector._estimate_scale_prior = Mock(return_value=(1.0, [0.9, 1.0, 1.1]))
    approx = [(10, 20, 30, 12)]
    detector._detect_coarse = Mock(return_value=approx)
    detector._refine_fine = Mock(
        return_value=([(10, 20, 30, 12, "member")], 1.05)
    )
    detector._detect_badges_multiscale = Mock()
    detector._detect_badges = Mock()

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 30, 12, "member")]
    assert s == 1.05
    detector._detect_coarse.assert_called_once_with(gray, [0.9, 1.0, 1.1], 1.0)
    detector._refine_fine.assert_called_once_with(
        gray, approx, [0.9, 1.0, 1.1], 1.0
    )
    detector._detect_badges_multiscale.assert_not_called()
    detector._detect_badges.assert_not_called()
    assert detector._scale == 1.05
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100


def test_edge_05():
    """edge_case:
    input: multi_scale=True、self._scale=None、coarse_to_fine=True、scale_step=0.05。mock: _detect_coarse は []、_detect_badges_multiscale は引数のスケール集合に関わらず ([], 1.0) を返し、_detect_badges(gray) は [(10, 20, 124, 37, 'leader')] を返す
    expected: 全経路が空のため単一スケールフォールバック (([(10, 20, 124, 37, 'leader')], 1.0)) を返すが、self._scale / _scale_fw / _scale_fh は更新されず None のまま（フォールバック値 1.0 のキャッシュ汚染防止）
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector.coarse_to_fine = True
    detector.scale_step = 0.05
    detector._scale = None
    detector._scale_fw = None
    detector._scale_fh = None
    detector._estimate_scale_prior = Mock(return_value=(1.0, [0.9, 1.0, 1.1]))
    detector._detect_coarse = Mock(return_value=[])
    detector._refine_fine = Mock()
    detector._detect_badges_multiscale = Mock(return_value=([], 1.0))
    detector._detect_badges = Mock(
        return_value=[(10, 20, 124, 37, "leader")]
    )

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 124, 37, "leader")]
    assert s == 1.0
    # 限定スケール集合 + フルスウィープ（31 要素、0.5〜2.0）の計 2 回
    assert detector._detect_badges_multiscale.call_count == 2
    first_call = detector._detect_badges_multiscale.call_args_list[0]
    second_call = detector._detect_badges_multiscale.call_args_list[1]
    assert first_call.args == (gray, [0.9, 1.0, 1.1], 1.0)
    assert second_call.args[0] is gray
    assert second_call.args[1][0] == 0.5
    assert second_call.args[1][-1] == 2.0
    assert len(second_call.args[1]) == 31
    assert second_call.args[2] == 1.0
    detector._detect_badges.assert_called_once_with(gray)
    # 検出不毛時はキャッシュを更新しない（汚染防止）
    assert detector._scale is None
    assert detector._scale_fw is None
    assert detector._scale_fh is None


def test_edge_06():
    """edge_case:
    input: multi_scale=True、self._scale=None、coarse_to_fine=False。mock: _estimate_scale_prior(200) は (1.0, [0.9, 1.0, 1.1])、限定スケール集合の _detect_badges_multiscale は ([], 1.0)、フルスウィープの _detect_badges_multiscale は ([(10, 20, 86, 25, 'member')], 0.7) を返す
    expected: coarse_to_fine=False のため _detect_coarse / _refine_fine は呼ばれず、フルスウィープの結果 (([(10, 20, 86, 25, 'member')], 0.7)) を返し、self._scale=0.7 に更新される
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector.coarse_to_fine = False
    detector.scale_step = 0.05
    detector._scale = None
    detector._scale_fw = None
    detector._scale_fh = None
    detector._estimate_scale_prior = Mock(return_value=(1.0, [0.9, 1.0, 1.1]))
    detector._detect_coarse = Mock()
    detector._refine_fine = Mock()

    def multiscale(gray_arg, S, s0):
        if len(S) == 3:
            return [], 1.0
        return [(10, 20, 86, 25, "member")], 0.7

    detector._detect_badges_multiscale = Mock(side_effect=multiscale)
    detector._detect_badges = Mock()

    gray = [[128] * 4 for _ in range(4)]
    badges, s = detector._resolve_badges(gray, 200, 100)

    assert badges == [(10, 20, 86, 25, "member")]
    assert s == 0.7
    detector._detect_coarse.assert_not_called()
    detector._refine_fine.assert_not_called()
    assert detector._detect_badges_multiscale.call_count == 2
    detector._detect_badges.assert_not_called()
    assert detector._scale == 0.7
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100


def test_edge_07():
    """回帰テスト（チケット: card-detector-scale-cache-pollution）:
    input: 1 フレーム目で全検出経路が empty（mock: _detect_coarse=[],
    _detect_badges_multiscale=([], 1.0), _detect_badges=[]）、2 フレーム目は
    同一サイズで検出成功する（mock: _detect_badges_multiscale は
    ([(10, 20, 124, 37, 'member')], 1.15) を返す）
    expected: 1 フレーム目の不毛が self._scale を汚染しない（None のまま）。
    2 フレーム目でキャッシュ再利用（_detect_at_scale）ではなく多スケール
    再探索行われ、勝者スケール 1.15 がキャッシュされる
    """
    detector = _make_detector()
    detector.multi_scale = True
    detector.scale_cache = True
    detector.coarse_to_fine = True
    detector.scale_step = 0.05
    detector._scale = None
    detector._scale_fw = None
    detector._scale_fh = None
    detector._estimate_scale_prior = Mock(return_value=(1.0, [0.9, 1.0, 1.1]))
    detector._detect_coarse = Mock(return_value=[])
    detector._refine_fine = Mock()
    detector._detect_at_scale = Mock(return_value=[(10, 20, 124, 37, "member")])
    detector._detect_badges = Mock(return_value=[])

    gray1 = [[128] * 4 for _ in range(4)]
    # 1 フレーム目: 限定スケール集合もフルスウィープも空 → 単一スケールも空
    detector._detect_badges_multiscale = Mock(return_value=([], 1.0))
    badges1, s1 = detector._resolve_badges(gray1, 200, 100)
    assert badges1 == []
    assert s1 == 1.0
    assert detector._scale is None  # 汚染しない
    assert detector._detect_at_scale.called is False

    # 2 フレーム目: 同一サイズだが検出成功する
    detector._detect_badges_multiscale = Mock(
        return_value=([(10, 20, 142, 42, "member")], 1.15)
    )
    gray2 = [[200] * 4 for _ in range(4)]
    badges2, s2 = detector._resolve_badges(gray2, 200, 100)

    assert badges2 == [(10, 20, 142, 42, "member")]
    assert s2 == 1.15
    # キャッシュ再利用でなく多スケール再探索行われている
    detector._detect_at_scale.assert_not_called()
    detector._detect_badges_multiscale.assert_called_once_with(
        gray2, [0.9, 1.0, 1.1], 1.0
    )
    assert detector._scale == 1.15
    assert detector._scale_fw == 200
    assert detector._scale_fh == 100