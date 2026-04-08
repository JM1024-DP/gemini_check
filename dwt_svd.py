"""
dwt_svd.py
----------
DWT+SVD 방식의 영역 단위 워터마크 embed / extract 함수
- DWT로 HL·LH 서브밴드를 분리한 뒤 각 블록에 SVD를 적용
- 특이값 S[0]에 워터마크 비트를 가산하는 방식
- dwt_level 파라미터로 1-level / 2-level 구분 (전역변수 없음)
"""

import numpy as np
from dwt import haar_dwt2, haar_idwt2, dwt2_level2, idwt2_level2


# ──────────────────────────────────────────────
# 레벨별 타겟 밴드 선택 (dwt.py의 _get_target_bands와 동일 인터페이스)
# ──────────────────────────────────────────────

def _get_target_bands_svd(block: np.ndarray, dwt_level: int):
    """
    dwt_level에 따라 HL, LH 밴드와 재구성 함수를 반환.
    Returns: (HL, LH, recon_fn, bh2, bw2)
    """
    if dwt_level == 1:
        bh2, bw2 = block.shape[0] // 2 * 2, block.shape[1] // 2 * 2
        block = block[:bh2, :bw2]
        LL, (HL, LH, HH) = haar_dwt2(block)

        def recon():
            return haar_idwt2(LL, (HL, LH, HH))

        return HL, LH, recon, bh2, bw2
    else:
        bh2, bw2 = block.shape[0] // 4 * 4, block.shape[1] // 4 * 4
        block = block[:bh2, :bw2]
        coeffs = dwt2_level2(block)
        HL, LH = coeffs['HL2'], coeffs['LH2']

        def recon():
            return idwt2_level2(coeffs)

        return HL, LH, recon, bh2, bw2


# ──────────────────────────────────────────────
# 영역 단위 SVD Embed
# ──────────────────────────────────────────────

def embed_region(
    ch: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    wm: np.ndarray,
    alpha: float,
    dwt_level: int,
) -> tuple:
    """
    채널 ch의 (y,x,bh,bw) 영역에 SVD 방식으로 워터마크 wm을 embed.
    HL·LH 서브밴드를 서브블록으로 나눠 각 SVD의 S[0]에 비트 가산.

    Returns: (modified_ch, success_flag)
    """
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return ch, False

    block = ch[y:y + bh2, x:x + bw2].copy().astype(np.float64)
    HL, LH, recon, bh2, bw2 = _get_target_bands_svd(block, dwt_level)

    n = len(wm)
    for band in [HL, LH]:
        bhr, bwr = band.shape
        ss = max(2, min(bhr, bwr) // max(1, int(np.ceil(np.sqrt(n)))))
        idx = 0
        for by in range(0, bhr - ss + 1, ss):
            for bx in range(0, bwr - ss + 1, ss):
                if idx >= n:
                    break
                sb = band[by:by + ss, bx:bx + ss]
                U, S, Vt = np.linalg.svd(sb, full_matrices=True)
                S[0] = max(S[0] + alpha * (2 * wm[idx] - 1), 0.0)
                Sm = np.zeros_like(sb)
                for k in range(min(len(S), ss)):
                    Sm[k, k] = S[k]
                band[by:by + ss, bx:bx + ss] = U @ Sm @ Vt
                idx += 1
            if idx >= n:
                break

    out = ch.copy().astype(np.float64)
    out[y:y + bh2, x:x + bw2] = recon()
    return out, True


# ──────────────────────────────────────────────
# 영역 단위 SVD Non-blind Extract
# ──────────────────────────────────────────────

def extract_region_nb(
    wch: np.ndarray, och: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    nb: int, alpha: float,
    dwt_level: int,
) -> np.ndarray | None:
    """Non-blind 추출: 원본(och)과 워터마크 이미지(wch)의 SVD S[0] 차이로 비트 복원"""
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return None

    HLw, LHw, _, _, _ = _get_target_bands_svd(
        wch[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)
    HLo, LHo, _, _, _ = _get_target_bands_svd(
        och[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)

    ab = {}
    for name, bw_, bo_ in [('HL', HLw, HLo), ('LH', LHw, LHo)]:
        bhr, bwr = bw_.shape
        ss = max(2, min(bhr, bwr) // max(1, int(np.ceil(np.sqrt(nb)))))
        bits = []
        idx = 0
        for by in range(0, bhr - ss + 1, ss):
            for bx in range(0, bwr - ss + 1, ss):
                if idx >= nb:
                    break
                _, Sw, _ = np.linalg.svd(bw_[by:by + ss, bx:bx + ss], full_matrices=False)
                _, So, _ = np.linalg.svd(bo_[by:by + ss, bx:bx + ss], full_matrices=False)
                bits.append(1.0 if Sw[0] - So[0] > 0 else 0.0)
                idx += 1
            if idx >= nb:
                break
        ab[name] = bits

    hl, lh = ab['HL'], ab['LH']
    if len(hl) >= nb and len(lh) >= nb:
        return np.array([1.0 if hl[i] + lh[i] >= 1 else 0.0 for i in range(nb)])
    if len(hl) >= nb:
        return np.array(hl[:nb])
    if len(lh) >= nb:
        return np.array(lh[:nb])
    return None


# ──────────────────────────────────────────────
# 영역 단위 SVD Blind Extract
# ──────────────────────────────────────────────

def extract_region_blind(
    wch: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    nb: int, alpha: float,
    dwt_level: int,
) -> np.ndarray | None:
    """
    Blind 추출: 원본 없이 SVD S[0]의 이웃 중앙값 비교로 비트 복원
    (슬라이딩 윈도우 중앙값 기준 상대 비교)
    """
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return None

    HLw, LHw, _, _, _ = _get_target_bands_svd(
        wch[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)

    ab = {}
    for name, band in [('HL', HLw), ('LH', LHw)]:
        bhr, bwr = band.shape
        ss = max(2, min(bhr, bwr) // max(1, int(np.ceil(np.sqrt(nb)))))
        svals = []
        idx = 0
        for by in range(0, bhr - ss + 1, ss):
            for bx in range(0, bwr - ss + 1, ss):
                if idx >= nb:
                    break
                _, S, _ = np.linalg.svd(band[by:by + ss, bx:bx + ss], full_matrices=False)
                svals.append(S[0])
                idx += 1
            if idx >= nb:
                break

        if len(svals) < nb:
            ab[name] = []
            continue

        sa   = np.array(svals[:nb])
        win  = 5
        bits = []
        for i in range(len(sa)):
            s, e = max(0, i - win), min(len(sa), i + win + 1)
            nei  = np.concatenate([sa[s:i], sa[i + 1:e]])
            bits.append(1.0 if sa[i] > (np.median(nei) if len(nei) > 0 else sa[i]) else 0.0)
        ab[name] = bits

    hl, lh = ab.get('HL', []), ab.get('LH', [])
    if len(hl) >= nb and len(lh) >= nb:
        return np.array([1.0 if hl[i] + lh[i] >= 1 else 0.0 for i in range(nb)])
    if len(hl) >= nb:
        return np.array(hl[:nb])
    if len(lh) >= nb:
        return np.array(lh[:nb])
    return None
