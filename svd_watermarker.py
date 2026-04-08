"""
svd_watermarker.py
------------------
DWT+SVD 워터마킹 핵심 클래스 SVDWatermarker
- embed  : SVD 방식으로 이미지에 워터마크 삽입
- extract: 워터마크 추출 (non-blind / blind)
- run    : 전체 실험 파이프라인 실행

재사용 모듈: bcd / entropy / metrics / attacks / visualizer / akaze_template
SVD 전용 모듈: dwt_svd
"""

import os
import json

import numpy as np
import cv2

from bcd import bcd_encode, bcd_decode, validate_bcd_input
from utf8 import utf8_encode, utf8_decode, validate_utf8_input
from dwt_svd import embed_region, extract_region_nb, extract_region_blind
from entropy import compute_entropy_map, find_low_entropy_regions
from metrics import psnr, ssim, nc, ber, optimize_alpha, majority_vote
from attacks import build_attack_catalog, GEO_ATTACKS
from visualizer import (
    save_entropy_map,
    save_embedding_regions,
    save_akaze_improvement,
    save_full_analysis,
    save_attack_charts,
    save_compare,
)
from akaze_template import (
    create_akaze_template,
    save_template,
    extract_with_geometric_correction,
)

METHOD_LABEL = "DWT+SVD"


class SVDWatermarker:
    """
    DWT+SVD (1 or 2-level) 기반 디지털 워터마킹 클래스.

    Parameters
    ----------
    dwt_level   : int   DWT 분해 레벨 (1 또는 2, 기본 1)
    target_psnr : float 목표 PSNR (dB, 기본 40.0)
    """

    def __init__(self, dwt_level: int = 1, target_psnr: float = 40.0) -> None:
        if dwt_level not in (1, 2):
            raise ValueError("dwt_level must be 1 or 2")
        self.dwt_level   = dwt_level
        self.target_psnr = target_psnr

    # ──────────────────────────────────────────
    # 내부 헬퍼
    # ──────────────────────────────────────────

    @staticmethod
    def _to_y(img: np.ndarray) -> np.ndarray:
        """이미지 → YCrCb Y 채널 (float64)"""
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float64)[:, :, 0]
        return img.astype(np.float64)

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def embed(
        self,
        img: np.ndarray,
        wm_bits: np.ndarray,
        regions: list,
        alpha: float,
    ) -> tuple:
        """
        이미지의 지정 영역에 SVD 방식으로 워터마크 삽입.

        Parameters
        ----------
        img     : 원본 이미지 (BGR or gray)
        wm_bits : BCD 인코딩된 비트 배열
        regions : [(y, x, bh, bw, entropy), ...] 임베딩 영역 리스트
        alpha   : 임베딩 강도

        Returns
        -------
        (watermarked_img, embedded_regions)
        """
        result   = img.copy()
        embedded = []

        if len(result.shape) == 3:
            ycc = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float64)
            ch  = ycc[:, :, 0]
        else:
            ch = result.copy().astype(np.float64)

        for y, x, bh, bw, _ent in regions:
            ch_new, ok = embed_region(ch, y, x, bh, bw, wm_bits, alpha, self.dwt_level)
            if ok:
                ch = ch_new
                embedded.append((y, x, bh, bw))

        if len(result.shape) == 3:
            ycc[:, :, 0] = ch
            result = cv2.cvtColor(
                np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR
            )
        else:
            result = np.clip(ch, 0, 255).astype(np.uint8)

        return result, embedded

    def extract(
        self,
        wm_img: np.ndarray,
        orig_img: np.ndarray | None,
        regions: list,
        nb: int,
        alpha: float,
        blind: bool = False,
    ) -> tuple:
        """
        워터마크 추출.

        Parameters
        ----------
        wm_img   : 워터마크 삽입된 이미지
        orig_img : 원본 이미지 (non-blind 시 필요, blind=True면 None 가능)
        regions  : [(y, x, bh, bw), ...] 임베딩 영역
        nb       : 비트 수
        alpha    : 임베딩 강도
        blind    : True → 원본 없이 추출

        Returns
        -------
        (bits, n_valid_regions)
        """
        wch = self._to_y(wm_img)
        och = self._to_y(orig_img) if (not blind and orig_img is not None) else None
        accumulated = []

        for y, x, bh, bw in regions:
            if y + bh > wch.shape[0] or x + bw > wch.shape[1]:
                continue

            if blind:
                bits = extract_region_blind(wch, y, x, bh, bw, nb, alpha, self.dwt_level)
            else:
                if och is None or y + bh > och.shape[0] or x + bw > och.shape[1]:
                    continue
                bits = extract_region_nb(wch, och, y, x, bh, bw, nb, alpha, self.dwt_level)

            if bits is not None and len(bits) == nb:
                accumulated.append(bits)

        if not accumulated:
            return np.zeros(nb), 0

        result_bits = (np.mean(np.array(accumulated), axis=0) >= 0.5).astype(np.float64)
        return result_bits, len(accumulated)

    def extract_votes(
        self,
        wm_img: np.ndarray,
        orig_img: np.ndarray | None,
        regions: list,
        nb: int,
        alpha: float,
        decode_fn,
        ground_truth: str,
        blind: bool = False,
    ) -> tuple[str, str]:
        """
        각 영역을 독립적으로 추출·디코딩하여 다수결 투표로 복원/손상 판정.

        영역 n개가 각각 1표를 행사하며, 최다 득표 디코딩 결과가
        ground_truth와 일치하면 '복원', 다르면 '손상'으로 판정합니다.
        n이 클수록 투표 신뢰도가 높아집니다 (15개 이상 권장).

        Parameters
        ----------
        decode_fn    : bits → str  (bcd_decode 또는 utf8_decode)
        ground_truth : 원래 삽입한 워터마크 코드 문자열

        Returns
        -------
        (winner_code, verdict)
            winner_code : 최다 득표 디코딩 결과 문자열
            verdict     : '복원' | '손상'
        """
        wch = self._to_y(wm_img)
        och = self._to_y(orig_img) if (not blind and orig_img is not None) else None

        decoded_list = []
        for y, x, bh, bw in regions:
            if y + bh > wch.shape[0] or x + bw > wch.shape[1]:
                continue
            if blind:
                bits = extract_region_blind(wch, y, x, bh, bw, nb, alpha, self.dwt_level)
            else:
                if och is None or y + bh > och.shape[0] or x + bw > och.shape[1]:
                    continue
                bits = extract_region_nb(wch, och, y, x, bh, bw, nb, alpha, self.dwt_level)

            if bits is not None and len(bits) == nb:
                decoded_list.append(decode_fn(bits))

        return majority_vote(decoded_list, ground_truth)

    def run(
        self,
        image_path: str,
        output_dir: str = "results_dwt_svd",
        watermark_code: str = "930616",
        attack_catalog: dict | None = None,
        geo_set: set | None = None,
        include_blind: bool = False,
        n_regions: int | None = None,
        encoding: str = "bcd",
    ) -> list:
        """
        전체 실험 파이프라인 실행:
        1. 이미지 로드 및 전처리
        2. 워터마크 인코딩 (BCD 또는 UTF-8)
        3. AKAZE 템플릿 생성
        4. 엔트로피 맵 계산 및 영역 탐색
        5. alpha 최적화
        6. 워터마크 삽입 (SVD)
        7. 공격 실험 (attack_catalog 지정 or 기본 22종)

        Parameters
        ----------
        attack_catalog : dict | None
            {name: callable} 공격 딕셔너리. None이면 기본 22종(attacks.py) 사용.
        geo_set : set | None
            기하학적 공격 이름 집합. None이면 기본 GEO_ATTACKS 사용.
        include_blind : bool
            True 시 Blind 추출 결과도 터미널·JSON·차트에 포함. 기본 False (Non-blind만).
        encoding : str
            워터마크 인코딩 방식. 'bcd' (숫자 전용) 또는 'utf8' (임의 문자열).
        8. 결과 저장 (JSON + PNG)

        Returns
        -------
        results : list of dict  공격별 평가 결과
        """
        # ── 인코딩 함수 선택 ───────────────────
        encoding = encoding.lower()
        if encoding == "utf8":
            encode_fn  = utf8_encode
            decode_fn  = utf8_decode
            enc_label  = "UTF-8"
            ok, err    = validate_utf8_input(watermark_code)
        elif encoding == "bcd":
            encode_fn  = bcd_encode
            decode_fn  = bcd_decode
            enc_label  = "BCD"
            ok, err    = validate_bcd_input(watermark_code)
        else:
            print(f"Error: 지원하지 않는 인코딩 방식 '{encoding}'. 'bcd' 또는 'utf8'을 사용하세요.")
            return []

        if not ok:
            print(err)
            return []

        os.makedirs(output_dir, exist_ok=True)

        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Cannot load {image_path}")
            return []

        div  = 2 if self.dwt_level == 1 else 4
        h, w = img.shape[:2]
        img  = img[:h // div * div, :w // div * div]
        print(f"Image: {img.shape} | DWT Level: {self.dwt_level}")

        # ── 인코딩 ────────────────────────────
        wm_bits = encode_fn(watermark_code)
        nb      = len(wm_bits)
        print(f"Watermark: {watermark_code} → {enc_label} {nb} bits")

        # ── AKAZE 템플릿 ───────────────────────
        print("\n--- AKAZE Template ---")
        tmpl = create_akaze_template(img)
        save_template(tmpl, os.path.join(output_dir, 'akaze_template.json'))

        # ── 엔트로피 분석 ──────────────────────
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        emap  = compute_entropy_map(gray)
        save_entropy_map(emap, output_dir, method=METHOD_LABEL)

        regions = find_low_entropy_regions(emap, 64, nb, mx=n_regions)
        actual  = len(regions)
        if actual < n_regions:
            print(f"[WARNING] 요청 영역 수({n_regions})가 이미지 내 최대 가능 영역 수({actual})를 초과합니다. "
                  f"{actual}개 영역으로 자동 조정됩니다.")
        print(f"Found {actual} embedding regions")
        save_embedding_regions(img, regions, output_dir)

        # ── Alpha 최적화 ───────────────────────
        print(f"Optimizing alpha (target PSNR={self.target_psnr} dB)...")
        alpha = optimize_alpha(img, wm_bits, regions, self.embed, self.target_psnr)
        print(f"Alpha: {alpha:.4f}")

        # ── 워터마크 삽입 ──────────────────────
        wm_img, embedded = self.embed(img, wm_bits, regions, alpha)
        print(f"Embedded in {len(embedded)} regions")
        cv2.imwrite(os.path.join(output_dir, 'watermarked.png'), wm_img)

        pv = psnr(img, wm_img)
        sv = ssim(img, wm_img)
        print(f"PSNR: {pv:.2f} dB, SSIM: {sv:.4f}")

        # ── 공격 없이 추출 ─────────────────────
        enb, _ = self.extract(wm_img, img,  embedded, nb, alpha, blind=False)
        eb,  _ = self.extract(wm_img, None, embedded, nb, alpha, blind=True)

        # ── No-Attack 투표 판정 ────────────────
        _, vna_nb = self.extract_votes(wm_img, img,  embedded, nb, alpha,
                                       decode_fn, watermark_code, blind=False)
        _, vna_b  = self.extract_votes(wm_img, None, embedded, nb, alpha,
                                       decode_fn, watermark_code, blind=True)

        # ── extract 콜백 (AKAZE용) ────────────
        ext_nb = lambda w, o, r, n, a: self.extract(w, o, r, n, a, blind=False)
        ext_b  = lambda w, o, r, n, a: self.extract(w, o, r, n, a, blind=True)

        # ── 공격 카탈로그 ──────────────────────
        attacks      = attack_catalog if attack_catalog is not None else build_attack_catalog()
        active_geo   = geo_set if geo_set is not None else GEO_ATTACKS

        # ── No-Attack 결과 ─────────────────────
        _no_atk = {
            'attack':       'No Attack',
            'ber_nb':       ber(wm_bits, enb), 'nc_nb':     nc(wm_bits, enb),  'dec_nb':     decode_fn(enb),
            'verdict_nb':   vna_nb,
            'ber_nb_ak':    ber(wm_bits, enb), 'nc_nb_ak':  nc(wm_bits, enb),  'dec_nb_ak':  decode_fn(enb),
            'verdict_nb_ak': vna_nb,
            'akaze': 'N/A', 'psnr': pv, 'ssim': sv,
        }
        if include_blind:
            _no_atk.update({
                'ber_b':       ber(wm_bits, eb), 'nc_b':    nc(wm_bits, eb),  'dec_b':    decode_fn(eb),
                'verdict_b':   vna_b,
                'ber_b_ak':    ber(wm_bits, eb), 'nc_b_ak': nc(wm_bits, eb),  'dec_b_ak': decode_fn(eb),
                'verdict_b_ak': vna_b,
            })
        results = [_no_atk]

        # ── 헤더 출력 ──────────────────────────
        _V = {'복원': 'OK', '손상': 'NG'}   # 터미널 정렬용 ASCII 약어
        if include_blind:
            hdr = (f"{'Attack':<18} {'BER(NB)':<9} {'NC(NB)':<9} {'Dec(NB)':<9} {'Vrd':<4} "
                   f"{'BER(B)':<9} {'NC(B)':<9} {'Dec(B)':<9} {'Vrd':<4} | "
                   f"{'BER_AK(NB)':<11} {'NC_AK(NB)':<11} {'BER_AK(B)':<11} {'Vrd_AK':<7} {'AKAZE':<14}")
            sep_w = 168
        else:
            hdr = (f"{'Attack':<18} {'BER(NB)':<9} {'NC(NB)':<9} {'Dec':<8} {'Vrd':<4} | "
                   f"{'BER_AK':<9} {'NC_AK':<9} {'Dec_AK':<8} {'Vrd_AK':<7} {'AKAZE':<14}")
            sep_w = 130
        print("\n" + "=" * sep_w)
        print(hdr)
        print("=" * sep_w)
        r0 = results[0]
        if include_blind:
            print(f"{'No Attack':<18} {r0['ber_nb']:<9.4f} {r0['nc_nb']:<9.4f} {r0['dec_nb']:<9} {_V[r0['verdict_nb']]:<4} "
                  f"{r0['ber_b']:<9.4f} {r0['nc_b']:<9.4f} {r0['dec_b']:<9} {_V[r0['verdict_b']]:<4} | "
                  f"{'--':<11} {'--':<11} {'--':<11} {'--':<7} {'N/A':<14}")
        else:
            print(f"{'No Attack':<18} {r0['ber_nb']:<9.4f} {r0['nc_nb']:<9.4f} {r0['dec_nb']:<8} {_V[r0['verdict_nb']]:<4} | "
                  f"{'--':<9} {'--':<9} {'--':<8} {'--':<7} {'N/A':<14}")

        # ── 공격 루프 ──────────────────────────
        for an, af in attacks.items():
            try:
                ai = af(wm_img.copy())

                # 크기 변경 공격 대응 — 추출·투표 모두 동일 이미지 사용
                ai_eval = cv2.resize(ai, (img.shape[1], img.shape[0])) \
                          if ai.shape[:2] != img.shape[:2] else ai

                enr, _ = self.extract(ai_eval, img,  embedded, nb, alpha, blind=False)
                ebr, _ = self.extract(ai_eval, None, embedded, nb, alpha, blind=True) \
                         if include_blind else (None, 0)

                # 영역별 독립 추출 → 투표 판정
                _, vnb_nb = self.extract_votes(ai_eval, img, embedded, nb, alpha,
                                               decode_fn, watermark_code, blind=False)
                _, vnb_b  = self.extract_votes(ai_eval, None, embedded, nb, alpha,
                                               decode_fn, watermark_code, blind=True) \
                            if include_blind else (None, '손상')

                ak = extract_with_geometric_correction(
                    ai, tmpl, img, embedded, nb, alpha, ext_nb, ext_b
                )

                bnb, nnb, dnb = ber(wm_bits, enr), nc(wm_bits, enr), decode_fn(enr)
                bb,  nb_,  db  = ber(wm_bits, ebr), nc(wm_bits, ebr), decode_fn(ebr) \
                                 if include_blind and ebr is not None else (0.0, 0.0, '')

                if 'bits_nonblind' in ak:
                    bna = ber(wm_bits, ak['bits_nonblind'])
                    nna = nc(wm_bits,  ak['bits_nonblind'])
                    dna = decode_fn(ak['bits_nonblind'])
                    vak_nb = '복원' if dna == watermark_code else '손상'
                else:
                    bna, nna, dna = bnb, nnb, dnb
                    vak_nb = vnb_nb

                bba = ber(wm_bits, ak['bits_blind'])
                nba = nc(wm_bits,  ak['bits_blind'])
                dba = decode_fn(ak['bits_blind'])
                _, vak_b = majority_vote([dba], watermark_code)

                p = psnr(img, ai) if ai.shape == img.shape else 0.0
                s = ssim(img, ai) if ai.shape == img.shape else 0.0

                td        = ak['match_info'].get('transpose_detected', False)
                ak_status = ak['match_info']['status']
                if td:
                    ak_status += ' [T]'

                _res = {
                    'attack':        an,
                    'ber_nb':        bnb,  'nc_nb':     nnb,  'dec_nb':     dnb,
                    'verdict_nb':    vnb_nb,
                    'ber_nb_ak':     bna,  'nc_nb_ak':  nna,  'dec_nb_ak':  dna,
                    'verdict_nb_ak': vak_nb,
                    'akaze': ak_status, 'psnr': p, 'ssim': s,
                }
                if include_blind:
                    _res.update({
                        'ber_b':       bb,   'nc_b':    nb_,  'dec_b':    db,
                        'verdict_b':   vnb_b,
                        'ber_b_ak':    bba,  'nc_b_ak': nba,  'dec_b_ak': dba,
                        'verdict_b_ak': vak_b,
                    })
                results.append(_res)

                geo_marker = " *" if an in active_geo else ""
                if include_blind:
                    print(f"{an:<18} {bnb:<9.4f} {nnb:<9.4f} {dnb:<9} {_V[vnb_nb]:<4} "
                          f"{bb:<9.4f} {nb_:<9.4f} {db:<9} {_V[vnb_b]:<4} | "
                          f"{bna:<11.4f} {nna:<11.4f} {bba:<11.4f} {_V[vak_nb]:<7} {ak_status:<14}{geo_marker}")
                else:
                    print(f"{an:<18} {bnb:<9.4f} {nnb:<9.4f} {dnb:<8} {_V[vnb_nb]:<4} | "
                          f"{bna:<9.4f} {nna:<9.4f} {dna:<8} {_V[vak_nb]:<7} {ak_status:<14}{geo_marker}")

            except Exception as e:
                print(f"{an:<18} ERROR: {e}")
                _err = {
                    'attack':        an,
                    'ber_nb':        1, 'nc_nb':     0, 'dec_nb':     'ERR',
                    'verdict_nb':    '손상',
                    'ber_nb_ak':     1, 'nc_nb_ak':  0, 'dec_nb_ak':  'ERR',
                    'verdict_nb_ak': '손상',
                    'akaze': 'error', 'psnr': 0, 'ssim': 0,
                }
                if include_blind:
                    _err.update({'ber_b': 1, 'nc_b': 0, 'dec_b': 'ERR',
                                 'verdict_b': '손상',
                                 'ber_b_ak': 1, 'nc_b_ak': 0, 'dec_b_ak': 'ERR',
                                 'verdict_b_ak': '손상'})

                results.append(_err)

        print("=" * sep_w)
        print("(* = geometric)  [T] = transpose detected by AKAZE")

        # ── 결과 저장 ──────────────────────────
        result_data = {
            'method':          f'{METHOD_LABEL}(Level-{self.dwt_level})+AKAZE',
            'watermark':       watermark_code,
            'encoding':        enc_label,
            'alpha':           float(alpha),
            'dwt_level':       self.dwt_level,
            'n_regions':       len(embedded),
            'psnr':            float(pv),
            'ssim':            float(sv),
            'akaze_keypoints': tmpl['n_keypoints'],
            'results':         results,
        }
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(result_data, f, indent=2)

        # ── 시각화 ─────────────────────────────
        save_compare(img, wm_img, alpha, pv, sv, output_dir, method=METHOD_LABEL)
        save_akaze_improvement(results, output_dir, method=METHOD_LABEL, geo_set=active_geo)
        save_full_analysis(
            img, wm_img, results, alpha, pv, sv, embedded, output_dir,
            method=METHOD_LABEL,
            filename='analysis_dwt_svd.png',
            include_blind=include_blind,
        )
        save_attack_charts(results, output_dir, method=METHOD_LABEL)

        print(f"\nResults saved to {output_dir}/")
        return results
