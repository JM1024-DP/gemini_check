"""
attacks.py
----------
워터마크 강인성 테스트용 공격 함수 모음
"""

import numpy as np
import cv2


def atk_jpeg(img: np.ndarray, q: int = 50) -> np.ndarray:
    """JPEG 압축 공격"""
    flag = cv2.IMREAD_COLOR if len(img.shape) == 3 else cv2.IMREAD_GRAYSCALE
    _, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(buf, flag)


def atk_crop(img: np.ndarray, r: float = 0.25) -> np.ndarray:
    """중앙 영역만 유지하는 크롭 공격 (주변을 0으로 마스킹)"""
    h, w = img.shape[:2]
    ch, cw = int(h * (1 - r)), int(w * (1 - r))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    out = np.zeros_like(img)
    out[y0:y0 + ch, x0:x0 + cw] = img[y0:y0 + ch, x0:x0 + cw]
    return out


def atk_noise(img: np.ndarray, sigma: float = 10) -> np.ndarray:
    """가우시안 노이즈 공격"""
    noisy = img.astype(float) + np.random.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def atk_scale(img: np.ndarray, f: float = 0.5) -> np.ndarray:
    """스케일 다운 후 원본 크기로 업스케일"""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * f), int(h * f)))
    return cv2.resize(small, (w, h))


def atk_rotate(img: np.ndarray, angle: float = 5) -> np.ndarray:
    """중앙 기준 회전 (BORDER_REFLECT 패딩)"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def atk_transpose(img: np.ndarray) -> np.ndarray:
    """행/열 전치 (Transpose)"""
    return np.transpose(img, (1, 0, 2)) if len(img.shape) == 3 else img.T


def atk_bright(img: np.ndarray, delta: int = 30) -> np.ndarray:
    """밝기 조정 공격"""
    return np.clip(img.astype(float) + delta, 0, 255).astype(np.uint8)


def atk_gamma(img: np.ndarray, g: float = 1.5) -> np.ndarray:
    """감마 보정 공격"""
    table = np.array([((v / 255) ** (1 / g)) * 255 for v in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


def atk_shear(img: np.ndarray, s: float = 0.1) -> np.ndarray:
    """수평 전단(Shear) 공격 후 원본 크기로 리사이즈"""
    h, w = img.shape[:2]
    M  = np.float32([[1, s, 0], [0, 1, 0]])
    nw = int(w + abs(s) * h)
    out = cv2.warpAffine(img, M, (nw, h), borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(out, (w, h))


# ──────────────────────────────────────────────
# 공격 카탈로그 (이름 → callable)
# ──────────────────────────────────────────────

def build_attack_catalog() -> dict:
    """
    run_dwt_watermark에서 사용할 공격 딕셔너리를 반환.
    Returns: {attack_name: callable(img) -> attacked_img}
    """
    return {
        'JPEG_Q50':      lambda i: atk_jpeg(i, 50),
        'JPEG_Q30':      lambda i: atk_jpeg(i, 30),
        'JPEG_Q10':      lambda i: atk_jpeg(i, 10),
        'Crop_25%':      lambda i: atk_crop(i, 0.25),
        'Crop_50%':      lambda i: atk_crop(i, 0.50),
        'Gauss_s5':      lambda i: atk_noise(i, 5),
        'Gauss_s15':     lambda i: atk_noise(i, 15),
        'Scale_50%':     lambda i: atk_scale(i, 0.5),
        'Scale_75%':     lambda i: atk_scale(i, 0.75),
        'Rotate_5':      lambda i: atk_rotate(i, 5),
        'Rotate_15':     lambda i: atk_rotate(i, 15),
        'Rotate_45':     lambda i: atk_rotate(i, 45),
        'Transpose':     atk_transpose,
        'Bright_+30':    lambda i: atk_bright(i, 30),
        'Bright_-30':    lambda i: atk_bright(i, -30),
        'Gamma_0.7':     lambda i: atk_gamma(i, 0.7),
        'Gamma_1.5':     lambda i: atk_gamma(i, 1.5),
        'Rot5+JPEG50':   lambda i: atk_jpeg(atk_rotate(i, 5), 50),
        'Rot15+Scale75': lambda i: atk_scale(atk_rotate(i, 15), 0.75),
        'Shear_0.05':    lambda i: atk_shear(i, 0.05),
        'Shear_0.1':     lambda i: atk_shear(i, 0.1),
        'Shear_0.2':     lambda i: atk_shear(i, 0.2),
    }


GEO_ATTACKS = {
    'Rotate_5', 'Rotate_15', 'Rotate_45',
    'Transpose',
    'Scale_50%', 'Scale_75%',
    'Rot5+JPEG50', 'Rot15+Scale75',
    'Shear_0.05', 'Shear_0.1', 'Shear_0.2',
}
