"""
dwt.py
------
Haar DWT 1/2-레벨 변환 및 영역 단위 워터마크 embed/extract 함수
- DWT_LEVEL 전역변수 제거 → 모든 함수에 dwt_level 파라미터로 전달
"""

import numpy as np


# ──────────────────────────────────────────────
# Haar DWT / IDWT (1-level)
# ──────────────────────────────────────────────

def haar_dwt2(img: np.ndarray):
    """2D Haar DWT (1-level) → (LL, (HL, LH, HH))"""
    h, w = img.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    img = img[:h2, :w2].astype(np.float64)

    L  = (img[:, 0::2] + img[:, 1::2]) / 2
    H  = (img[:, 0::2] - img[:, 1::2]) / 2
    LL = (L[0::2, :] + L[1::2, :]) / 2
    LH = (L[0::2, :] - L[1::2, :]) / 2
    HL = (H[0::2, :] + H[1::2, :]) / 2
    HH = (H[0::2, :] - H[1::2, :]) / 2
    return LL, (HL, LH, HH)


def haar_idwt2(LL: np.ndarray, d: tuple) -> np.ndarray:
    """2D Haar IDWT (1-level)"""
    HL, LH, HH = d
    rh, rw = LL.shape

    L  = np.zeros((rh * 2, rw), dtype=np.float64)
    H_ = np.zeros((rh * 2, rw), dtype=np.float64)
    L[0::2, :]  = LL + LH
    L[1::2, :]  = LL - LH
    H_[0::2, :] = HL + HH
    H_[1::2, :] = HL - HH

    r = np.zeros((rh * 2, rw * 2), dtype=np.float64)
    r[:, 0::2] = L + H_
    r[:, 1::2] = L - H_
    return r


# ──────────────────────────────────────────────
# Haar DWT / IDWT (2-level)
# ──────────────────────────────────────────────

def dwt2_level2(img: np.ndarray) -> dict:
    """2D Haar DWT (2-level) → 계수 dict"""
    LL1, (HL1, LH1, HH1) = haar_dwt2(img)
    LL2, (HL2, LH2, HH2) = haar_dwt2(LL1)
    return {
        'LL2': LL2, 'HL2': HL2, 'LH2': LH2, 'HH2': HH2,
        'HL1': HL1, 'LH1': LH1, 'HH1': HH1,
        'shape_L1': LL1.shape, 'shape_orig': img.shape,
    }


def idwt2_level2(c: dict) -> np.ndarray:
    """2D Haar IDWT (2-level)"""
    LL1 = haar_idwt2(c['LL2'], (c['HL2'], c['LH2'], c['HH2']))
    sh  = c['shape_L1']
    LL1 = LL1[:sh[0], :sh[1]]
    r   = haar_idwt2(LL1, (c['HL1'], c['LH1'], c['HH1']))
    so  = c['shape_orig']
    return r[:so[0], :so[1]]


# ──────────────────────────────────────────────
# 레벨별 타겟 밴드 선택
# ──────────────────────────────────────────────

def _get_target_bands(block: np.ndarray, dwt_level: int):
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
# 영역 단위 Embed / Extract
# ──────────────────────────────────────────────

def embed_region(
    ch: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    wm: np.ndarray,
    alpha: float,
    dwt_level: int,
) -> tuple:
    """
    채널 ch의 (y,x,bh,bw) 영역에 워터마크 wm을 embed.
    Returns: (modified_ch, success_flag)
    """
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return ch, False

    block = ch[y:y + bh2, x:x + bw2].copy().astype(np.float64)
    HL, LH, recon, bh2, bw2 = _get_target_bands(block, dwt_level)

    n = len(wm)
    for band in [HL, LH]:
        flat = band.flatten()
        if len(flat) >= n:
            for i in range(n):
                flat[i] += alpha * (2 * wm[i] - 1)
            band[:] = flat.reshape(band.shape)

    out = ch.copy().astype(np.float64)
    out[y:y + bh2, x:x + bw2] = recon()
    return out, True


def extract_region_nb(
    wch: np.ndarray, och: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    nb: int, alpha: float,
    dwt_level: int,
) -> np.ndarray | None:
    """Non-blind 추출: 원본 채널(och)과의 차이로 비트 복원"""
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return None

    HLw, LHw, _, _, _ = _get_target_bands(
        wch[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)
    HLo, LHo, _, _, _ = _get_target_bands(
        och[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)

    ab = {}
    for name, bw_, bo_ in [('HL', HLw, HLo), ('LH', LHw, LHo)]:
        diff = bw_.flatten() - bo_.flatten()
        ab[name] = [1.0 if diff[i] > 0 else 0.0 for i in range(min(nb, len(diff)))]

    hl, lh = ab['HL'], ab['LH']
    if len(hl) >= nb and len(lh) >= nb:
        return np.array([1.0 if hl[i] + lh[i] >= 1 else 0.0 for i in range(nb)])
    if len(hl) >= nb:
        return np.array(hl[:nb])
    if len(lh) >= nb:
        return np.array(lh[:nb])
    return None


def extract_region_blind(
    wch: np.ndarray,
    y: int, x: int, bh: int, bw: int,
    nb: int, alpha: float,
    dwt_level: int,
) -> np.ndarray | None:
    """Blind 추출: 원본 없이 이웃 계수 비교로 비트 복원"""
    div = 2 if dwt_level == 1 else 4
    bh2, bw2 = bh // div * div, bw // div * div
    if bh2 < div * 2 or bw2 < div * 2:
        return None

    HLw, LHw, _, _, _ = _get_target_bands(
        wch[y:y + bh2, x:x + bw2].astype(np.float64), dwt_level)

    ab = {}
    for name, band in [('HL', HLw), ('LH', LHw)]:
        flat = band.flatten()
        bits = []
        for i in range(min(nb, len(flat))):
            s, e = max(0, i - 2), min(len(flat), i + 3)
            nei = np.concatenate([flat[s:i], flat[i + 1:e]])
            bits.append(1.0 if flat[i] > (np.mean(nei) if len(nei) > 0 else 0) else 0.0)
        ab[name] = bits

    hl, lh = ab['HL'], ab['LH']
    if len(hl) >= nb and len(lh) >= nb:
        return np.array([1.0 if hl[i] + lh[i] >= 1 else 0.0 for i in range(nb)])
    if len(hl) >= nb:
        return np.array(hl[:nb])
    if len(lh) >= nb:
        return np.array(lh[:nb])
    return None
