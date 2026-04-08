"""
bcd.py
------
BCD (Binary Coded Decimal) 인코딩 / 디코딩 유틸리티

지원 문자 범위 (validate_bcd_input):
    - 비어있지 않을 것
    - 모든 문자가 ASCII 숫자(0-9)일 것
"""

import numpy as np


# ──────────────────────────────────────────────
# 검증
# ──────────────────────────────────────────────

def validate_bcd_input(s: str) -> tuple[bool, str]:
    """
    BCD 인코딩 가능 여부 검증.

    Parameters
    ----------
    s : 검증할 문자열

    Returns
    -------
    (is_valid: bool, error_message: str)
        is_valid가 True이면 error_message는 빈 문자열.
    """
    if not s:
        return False, "Error [BCD]: 워터마크 코드가 비어 있습니다."

    if not s.isdigit():
        # 어떤 문자가 문제인지 첫 번째 위치 표시
        for i, c in enumerate(s):
            if not c.isdigit():
                return False, (
                    f"Error [BCD]: 숫자(0-9)만 입력 가능합니다. "
                    f"허용되지 않는 문자 '{c}'가 위치 {i}에 있습니다.\n"
                    f"  → 문자를 포함한 워터마크는 --encoding utf8 옵션을 사용하세요."
                )

    return True, ""


# ──────────────────────────────────────────────
# 인코딩 / 디코딩
# ──────────────────────────────────────────────

def bcd_encode(s: str) -> np.ndarray:
    """숫자 문자열 → 4-bit BCD numpy 배열 (float64)"""
    bits = []
    for c in s:
        d = int(c)
        bits.extend([(d >> 3) & 1, (d >> 2) & 1, (d >> 1) & 1, d & 1])
    return np.array(bits, dtype=np.float64)


def bcd_decode(bits) -> str:
    """4-bit BCD numpy 배열 → 숫자 문자열"""
    bits = np.array(bits).flatten()
    n = len(bits) // 4 * 4
    result = ""
    for i in range(0, n, 4):
        d = int(bits[i]) * 8 + int(bits[i+1]) * 4 + int(bits[i+2]) * 2 + int(bits[i+3])
        result += str(d % 10) if d > 9 else str(d)
    return result
