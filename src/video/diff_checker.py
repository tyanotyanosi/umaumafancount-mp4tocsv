import cv2
import numpy as np


class DiffChecker:
    """前フレームとの差分を判定"""

    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.last_frame: np.ndarray | None = None
        # 直近で cvtColor したグレースケール画像とその変換元フレームのキャッシュ。
        # update が直前に比較したフレームをそのまま採用する場合、再変換を省略できる。
        self._gray: np.ndarray | None = None
        self._gray_src: object | None = None

    def is_different(self, current_frame: object) -> bool:
        """
        前フレームとの差分が閾値以上か判定
        True: 差分あり（処理必要）
        False: 差分なし（スキップ可能）
        """
        if self.last_frame is None:
            return True

        if self._gray is not None and self.last_frame is self._gray_src:
            gray_last = self._gray
        else:
            gray_last = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2GRAY)

        gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        self._gray = gray_current
        self._gray_src = current_frame

        if gray_current.shape != gray_last.shape:
            # 解像度が途中で変わった場合 → 差分ありとして扱う
            return True

        diff = cv2.absdiff(gray_current, gray_last)
        diff_rate = np.count_nonzero(diff) / (gray_current.shape[0] * gray_current.shape[1])

        return diff_rate >= self.threshold

    def update(self, frame: object):
        """現在フレームを保持"""
        reusable = self._gray is not None and frame is self._gray_src
        self.last_frame = frame.copy()
        if reusable:
            # コピーは元フレームと内容同一なので、キャッシュされたグレースケールを
            # そのまま再利用できる。参照先のみコピーへ付け替える。
            self._gray_src = self.last_frame
