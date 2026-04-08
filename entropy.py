"""
entropy.py
----------
엔트로피 맵 계산 및 저엔트로피 영역 탐색 유틸리티
"""

import numpy as np


def compute_entropy_map(gray: np.ndarray, bs: int = 32) -> np.ndarray:
    """
    그레이스케일 이미지의 픽셀 블록별 Shannon 엔트로피 맵 계산.

    Parameters
    ----------
    gray : np.ndarray  그레이스케일 이미지 (H×W, uint8)
    bs   : int         블록 크기 (기본 32)

    Returns
    -------
    em : np.ndarray  엔트로피 맵 (H×W, float64)
    """
    h, w = gray.shape
    em = np.full((h, w), np.inf)

    for y in range(0, h - bs + 1, bs // 4):
        for x in range(0, w - bs + 1, bs // 4):
            block = gray[y:y + bs, x:x + bs]
            hi, _ = np.histogram(block, 256, (0, 256))
            hi = hi / hi.sum()
            hi = hi[hi > 0]
            ent = -np.sum(hi * np.log2(hi))
            em[y:y + bs, x:x + bs] = np.minimum(em[y:y + bs, x:x + bs], ent)

    mx = em[em < np.inf].max() if np.any(em < np.inf) else 8.0
    em[em == np.inf] = mx
    return em


def find_low_entropy_regions(
    em: np.ndarray,
    bs: int,
    nb: int,
    mx: int | None = None,
) -> list:
    """
    엔트로피 맵에서 저엔트로피 영역을 우선순위 정렬 후 선택.

    Parameters
    ----------
    em : np.ndarray   엔트로피 맵
    bs : int          블록 크기
    nb : int          비트 수 (호출 인터페이스 유지용)
    mx : int | None   최대 선택 영역 수. None이면 이미지 내 가능한 전체 영역 반환.

    Returns
    -------
    List of (y, x, bh, bw, entropy_mean)
    """
    h, w = em.shape
    candidates = []

    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            candidates.append((np.mean(em[y:y + bs, x:x + bs]), y, x))

    candidates.sort()
    selected = []
    used = np.zeros((h, w), dtype=bool)

    for ent, y, x in candidates:
        if np.any(used[y:y + bs, x:x + bs]):
            continue
        selected.append((y, x, bs, bs, ent))
        used[y:y + bs, x:x + bs] = True
        if mx is not None and len(selected) >= mx:
            break

    return selected
