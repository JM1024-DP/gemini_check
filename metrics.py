"""
metrics.py
----------
화질 지표 (PSNR / SSIM / NC / BER) 및 alpha 최적화
다수결 투표 기반 복원/손상 판정 (majority_vote)
"""

import numpy as np
import cv2
from collections import Counter
from skimage.metrics import structural_similarity as ssim_metric


# ──────────────────────────────────────────────
# 화질 지표
# ──────────────────────────────────────────────

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB)"""
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 100.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural Similarity Index"""
    ag = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if len(a.shape) == 3 else a
    bg = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if len(b.shape) == 3 else b
    return float(ssim_metric(ag, bg, data_range=255))


def nc(o, e) -> float:
    """Normalized Correlation"""
    o2 = 2 * np.array(o, dtype=float) - 1
    e2 = 2 * np.array(e, dtype=float) - 1
    d  = np.sqrt(np.sum(o2 ** 2) * np.sum(e2 ** 2))
    return float(np.sum(o2 * e2) / d) if d else 0.0


def ber(o, e) -> float:
    """Bit Error Rate"""
    o, e = np.array(o).flatten(), np.array(e).flatten()
    n = min(len(o), len(e))
    return float(np.sum(o[:n] != e[:n])) / n if n else 1.0


# ──────────────────────────────────────────────
# 다수결 투표 기반 복원/손상 판정
# ──────────────────────────────────────────────

def majority_vote(decoded_list: list, ground_truth: str) -> tuple[str, str]:
    """
    각 영역 디코딩 결과 리스트에서 다수결로 최다 득표 코드를 선정하고 복원/손상 판정.

    워터마크 영역 수(n)가 많을수록 투표 신뢰도가 높아집니다.
    최소 15개 영역 이상을 권장합니다.

    Parameters
    ----------
    decoded_list  : 각 영역에서 독립적으로 디코딩된 코드 문자열 리스트
                    (bcd_decode 또는 utf8_decode 결과)
    ground_truth  : 원래 삽입한 워터마크 코드 문자열

    Returns
    -------
    (winner_code, verdict)
        winner_code : 최다 득표 코드 (동률 시 Counter.most_common 기준 첫 번째)
        verdict     : '복원' (winner == ground_truth) | '손상'

    Examples
    --------
    >>> majority_vote(['20260330','20260330','20260331'], '20260330')
    ('20260330', '복원')
    >>> majority_vote(['20260331','20260331','20260330'], '20260330')
    ('20260331', '손상')
    >>> majority_vote([], '20260330')
    ('', '손상')
    """
    if not decoded_list:
        return '', '손상'

    most_common = Counter(decoded_list).most_common()
    top_count   = most_common[0][1]

    # 최다 득표 수가 1표뿐이면 (= 모든 영역이 다른 값) 신뢰할 다수결 없음 → 손상
    if top_count == 1:
        return '', '손상'

    # 동률 1위가 여럿이면 (예: 3표:3표) ground_truth가 그 중 있어도 우연이므로 → 손상
    top_winners = [code for code, cnt in most_common if cnt == top_count]
    if len(top_winners) > 1:
        return '', '손상'

    winner  = top_winners[0]
    verdict = '복원' if winner == ground_truth else '손상'
    return winner, verdict


# ──────────────────────────────────────────────
# Alpha 최적화
# ──────────────────────────────────────────────

def optimize_alpha(
    img: np.ndarray,
    wm: np.ndarray,
    regions: list,
    embed_fn,
    target: float = 40.0,
) -> float:
    """
    이진 탐색으로 목표 PSNR을 만족하는 alpha 값을 탐색.

    Parameters
    ----------
    img       : 원본 이미지
    wm        : BCD 비트 배열
    regions   : 임베딩 영역 리스트
    embed_fn  : Watermarker.embed 메서드 (img, wm, regions, alpha) → (wm_img, embedded)
    target    : 목표 PSNR (dB, 기본 40.0)

    Returns
    -------
    최적 alpha (float)
    """
    lo, hi, best = 0.1, 80.0, 5.0
    for _ in range(25):
        mid = (lo + hi) / 2
        wi, _ = embed_fn(img, wm, regions, mid)
        p = psnr(img, wi)
        if abs(p - target) < 0.5:
            return mid
        elif p > target:
            lo = mid
        else:
            hi = mid
        best = mid
    return best
