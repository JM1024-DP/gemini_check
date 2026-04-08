"""
utf8.py
-------
UTF-8 기반 워터마크 인코딩 / 디코딩 유틸리티

bcd.py와 동일한 인터페이스(encode / decode)를 제공하며,
숫자 문자열만 지원하는 BCD와 달리 임의의 문자열을 지원합니다.

변환 방식:
    문자열 → UTF-8 바이트 → 비트 배열 (MSB first, float64)
    비트 배열 → 바이트 → UTF-8 문자열

지원 문자 범위 (validate_utf8_input):
    - 비어있지 않을 것
    - 모든 문자가 출력 가능(printable)할 것  (제어 문자 제외)
    - 최대 64자 이하  (UTF-8 최대 4바이트/문자 → 최대 2,048비트)
"""

from __future__ import annotations

import numpy as np


# ──────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────

MAX_CHARS = 64          # 지원 최대 문자 수
BITS_PER_BYTE = 8


# ──────────────────────────────────────────────
# 검증
# ──────────────────────────────────────────────

def validate_utf8_input(s: str) -> tuple[bool, str]:
    """
    UTF-8 인코딩 가능 여부 및 문자 범위 검증.

    Parameters
    ----------
    s : 검증할 문자열

    Returns
    -------
    (is_valid: bool, error_message: str)
        is_valid가 True이면 error_message는 빈 문자열.
    """
    if not s:
        return False, "Error [UTF-8]: 워터마크 코드가 비어 있습니다."

    if len(s) > MAX_CHARS:
        return False, (
            f"Error [UTF-8]: 문자열이 너무 깁니다 "
            f"({len(s)}자 > 최대 {MAX_CHARS}자)."
        )

    if not s.isprintable():
        # 어떤 문자가 문제인지 첫 번째 위치 표시
        for i, c in enumerate(s):
            if not c.isprintable():
                return False, (
                    f"Error [UTF-8]: 출력 불가능한 문자가 포함되어 있습니다 "
                    f"(위치 {i}, U+{ord(c):04X})."
                )

    try:
        s.encode("utf-8")
    except UnicodeEncodeError as e:
        return False, f"Error [UTF-8]: UTF-8 인코딩 실패 — {e}"

    return True, ""


# ──────────────────────────────────────────────
# 인코딩 / 디코딩
# ──────────────────────────────────────────────

def utf8_encode(s: str) -> np.ndarray:
    """
    문자열 → UTF-8 바이트 → 비트 배열 (float64, MSB first).

    Parameters
    ----------
    s : 인코딩할 문자열 (비어있으면 빈 배열 반환)

    Returns
    -------
    np.ndarray  shape=(N*8,), dtype=float64  (N = UTF-8 바이트 수)
    """
    raw   = s.encode("utf-8")
    bits  = []
    for byte in raw:
        for shift in range(BITS_PER_BYTE - 1, -1, -1):   # MSB → LSB
            bits.append(float((byte >> shift) & 1))
    return np.array(bits, dtype=np.float64)


def utf8_decode(bits: np.ndarray) -> str:
    """
    비트 배열 → UTF-8 바이트 → 문자열.

    Parameters
    ----------
    bits : float64 배열, 길이는 8의 배수여야 합니다.
           8의 배수가 아닌 나머지 비트는 무시됩니다.

    Returns
    -------
    str  디코딩된 문자열.
         UTF-8 디코딩 실패 시 replacement character(U+FFFD)를 사용해 복원.
    """
    bits = np.array(bits).flatten()
    n    = len(bits) // BITS_PER_BYTE * BITS_PER_BYTE   # 8의 배수로 자름

    byte_list = []
    for i in range(0, n, BITS_PER_BYTE):
        byte = 0
        for j in range(BITS_PER_BYTE):
            byte = (byte << 1) | int(round(bits[i + j]))
        byte_list.append(byte)

    return bytes(byte_list).decode("utf-8", errors="replace")


# ──────────────────────────────────────────────
# 간단 테스트 (직접 실행 시)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    samples = ["20260330", "Hello!", "한글테스트", "αβγδ", "abc 123!@#"]
    print(f"{'입력':<20} {'비트수':>6}  디코딩 결과")
    print("-" * 50)
    for text in samples:
        ok, msg = validate_utf8_input(text)
        if not ok:
            print(f"{text:<20}  {msg}")
            continue
        encoded = utf8_encode(text)
        decoded = utf8_decode(encoded)
        match   = "✓" if decoded == text else "✗"
        print(f"{text:<20} {len(encoded):>6}비트  {decoded}  {match}")
