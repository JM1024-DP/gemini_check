"""
Robustness_test_svd.py
-----------------------
DWT+SVD 워터마크 강인성 평가

삽입 방식:
  · DWT+SVD : SVDWatermarker (dwt_level=1), Non-blind 추출 (원본 필요)

공격  : 26종 (블러×4, JPEG×5, 노이즈×2, 기하×12, 색상×3)
Region: Multi-Region (엔트로피 기반 저복잡도 영역 N개)
지표  : BER + NC (평균 ± 표준편차)  |  비가시성: PSNR
기준선: No Attack 결과를 100% 기준으로 BER 상대 저하율 표시
출력  : 터미널 테이블 / CSV (결과 + PSNR 요약) / PNG (개별 1장)

실행: python Robustness_test_svd.py
     python Robustness_test_svd.py -w 20260330 -e bcd
     python Robustness_test_svd.py -w "Hello!" -e utf8
"""

import argparse
import csv
import random
import warnings

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from tqdm import tqdm

matplotlib.use('Agg')
matplotlib.rc('font', family='Malgun Gothic')
matplotlib.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

from svd_watermarker import SVDWatermarker
from bcd import bcd_encode, bcd_decode, validate_bcd_input
from utf8 import utf8_encode, utf8_decode, validate_utf8_input
from entropy import compute_entropy_map, find_low_entropy_regions
from metrics import psnr, optimize_alpha, ber as calc_ber, nc as calc_nc


# ══════════════════════════════════════════════════════════════════════════════
# ① 설정
# ══════════════════════════════════════════════════════════════════════════════
INPUT_DIR      = Path(r"D:\Project\watermark\BP_image")
OUTPUT_DIR     = Path(r"D:\Project\watermark\robustness_sync_results")

WATERMARK_CODE = "20260330"
N_REGIONS      = 3
RANDOM_SAMPLE  = True
MAX_IMAGES     = 20
RANDOM_SEED    = 42

DWT_LEVEL_SVD  = 1
TARGET_PSNR    = 40.0

BER_THRESHOLD  = 0.15
NC_THRESHOLD   = 0.85


# ══════════════════════════════════════════════════════════════════════════════
# ② 26종 공격 함수
# ══════════════════════════════════════════════════════════════════════════════

def atk_gauss_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def atk_median_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.medianBlur(img, ksize)


def atk_jpeg(img: np.ndarray, q: int) -> np.ndarray:
    """입력 채널 보존"""
    flag = cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, flag)


def atk_gauss_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """float64 연산으로 노이즈 분포 정확 유지"""
    noisy = img.astype(np.float64) + np.random.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def atk_scale(img: np.ndarray, factor: float) -> np.ndarray:
    """보간법 명시 — 축소: INTER_AREA, 복원: INTER_LINEAR"""
    h, w   = img.shape[:2]
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    small  = cv2.resize(img, (int(w * factor), int(h * factor)), interpolation=interp)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def atk_rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M    = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def atk_center_crop(img: np.ndarray, area_ratio: float) -> np.ndarray:
    """중앙 crop — crop 면적 ≈ area_ratio × (h × w), resize 없이 반환"""
    h, w    = img.shape[:2]
    crop_h  = int(h * np.sqrt(area_ratio))
    crop_w  = int(w * np.sqrt(area_ratio))
    y_start = (h - crop_h) // 2
    x_start = (w - crop_w) // 2
    return img[y_start:y_start + crop_h, x_start:x_start + crop_w]


def atk_random_crop(img: np.ndarray, area_ratio: float) -> np.ndarray:
    """랜덤 중심 crop — 4변이 원본 경계에 닿지 않음, 여유 부족 시 중앙 fallback"""
    h, w     = img.shape[:2]
    crop_h   = int(h * np.sqrt(area_ratio))
    crop_w   = int(w * np.sqrt(area_ratio))
    margin_y = h - crop_h
    margin_x = w - crop_w
    y_start  = np.random.randint(1, margin_y) if margin_y >= 2 else (h - crop_h) // 2
    x_start  = np.random.randint(1, margin_x) if margin_x >= 2 else (w - crop_w) // 2
    return img[y_start:y_start + crop_h, x_start:x_start + crop_w]


def atk_brightness(img: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(img.astype(np.float64) + delta, 0, 255).astype(np.uint8)


def atk_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    arr  = img.astype(np.float64)
    mean = arr.mean()
    return np.clip(mean + factor * (arr - mean), 0, 255).astype(np.uint8)


def build_attack_catalog() -> dict:
    return {
        # 블러 (4종)
        'GaussBlur_3x3':  lambda i: atk_gauss_blur(i, 3),
        'GaussBlur_5x5':  lambda i: atk_gauss_blur(i, 5),
        'MedianBlur_3x3': lambda i: atk_median_blur(i, 3),
        'MedianBlur_5x5': lambda i: atk_median_blur(i, 5),
        # JPEG (5종)
        'JPEG_Q10':       lambda i: atk_jpeg(i, 10),
        'JPEG_Q30':       lambda i: atk_jpeg(i, 30),
        'JPEG_Q50':       lambda i: atk_jpeg(i, 50),
        'JPEG_Q70':       lambda i: atk_jpeg(i, 70),
        'JPEG_Q90':       lambda i: atk_jpeg(i, 90),
        # 노이즈 (2종)
        'GaussNoise_s5':  lambda i: atk_gauss_noise(i, 5),
        'GaussNoise_s10': lambda i: atk_gauss_noise(i, 10),
        # 기하 (12종)
        'Scale_0.5x':     lambda i: atk_scale(i, 0.5),
        'Scale_0.75x':    lambda i: atk_scale(i, 0.75),
        'Scale_1.25x':    lambda i: atk_scale(i, 1.25),
        'Scale_1.5x':     lambda i: atk_scale(i, 1.5),
        'Rotate_30':      lambda i: atk_rotate(i,  30),
        'Rotate_70':      lambda i: atk_rotate(i,  70),
        'Rotate_-30':     lambda i: atk_rotate(i, -30),
        'Rotate_-70':     lambda i: atk_rotate(i, -70),
        'CenterCrop_80%': lambda i: atk_center_crop(i, 0.80),
        'CenterCrop_50%': lambda i: atk_center_crop(i, 0.50),
        'RandomCrop_80%': lambda i: atk_random_crop(i, 0.80),
        'RandomCrop_50%': lambda i: atk_random_crop(i, 0.50),
        # 색상 (3종)
        'Brightness_+30': lambda i: atk_brightness(i,  30),
        'Brightness_-30': lambda i: atk_brightness(i, -30),
        'Contrast_x1.5':  lambda i: atk_contrast(i, 1.5),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ③ 단일 이미지 평가 파이프라인
#    embed → No Attack 기준선 → attack × 26 → extract → BER / NC / PSNR
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_single_image(
    img_path: Path,
    svd_wm: SVDWatermarker,
    wm_bits: np.ndarray,
    attacks: dict,
    watermark_code: str,
    decode_fn,
) -> tuple:
    """
    Returns (res_svd, psnr_svd) 또는 실패 시 (None, None).
    res_svd: List[dict]  {'attack', 'ber', 'nc', 'verdict'}  — No Attack 포함
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None, None

    h, w    = img_bgr.shape[:2]
    img_bgr = img_bgr[:h // 2 * 2, :w // 2 * 2]
    nb      = len(wm_bits)

    emap        = compute_entropy_map(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    regions_svd = find_low_entropy_regions(emap, 64, nb, mx=N_REGIONS)

    if not regions_svd:
        print(f"  [SKIP] 영역 탐색 실패: {img_path.name}")
        return None, None

    alpha = optimize_alpha(img_bgr, wm_bits, regions_svd, svd_wm.embed, TARGET_PSNR)
    wm_svd, embedded_svd = svd_wm.embed(img_bgr, wm_bits, regions_svd, alpha)
    psnr_svd = float(psnr(img_bgr, wm_svd))

    b_svd_na, _ = svd_wm.extract(wm_svd, img_bgr, embedded_svd, nb, alpha, blind=False)
    _, verdict_na = svd_wm.extract_votes(
        wm_svd, img_bgr, embedded_svd, nb, alpha,
        decode_fn, watermark_code, blind=False)

    def _rec(name, b_rec, verdict):
        return {
            'attack':  name,
            'ber':     calc_ber(wm_bits, b_rec),
            'nc':      calc_nc(wm_bits, b_rec),
            'verdict': verdict,
        }

    res_svd = [_rec('No Attack', b_svd_na, verdict_na)]

    for atk_name, atk_fn in attacks.items():
        try:
            att = atk_fn(wm_svd.copy())
            if att.shape[:2] != img_bgr.shape[:2]:
                att = cv2.resize(att, (img_bgr.shape[1], img_bgr.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
            b, _ = svd_wm.extract(att, img_bgr, embedded_svd, nb, alpha, blind=False)
            _, verdict = svd_wm.extract_votes(
                att, img_bgr, embedded_svd, nb, alpha,
                decode_fn, watermark_code, blind=False)
            res_svd.append(_rec(atk_name, b, verdict))
        except Exception as e:
            print(f"    [SVD ERR] {atk_name}: {e}")
            res_svd.append({'attack': atk_name, 'ber': 1.0, 'nc': 0.0, 'verdict': '손상'})

    return res_svd, psnr_svd


# ══════════════════════════════════════════════════════════════════════════════
# ④ 다중 이미지 결과 집계 (평균 ± 표준편차 + 기준선 대비 BER 저하율)
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_results(all_svd: list, psnr_svd_list: list) -> tuple:
    """
    Returns (agg_svd, meta)
    agg_svd: attack / ber_mean / ber_std / nc_mean / nc_std / ber_rel(%) / verdict_rate
    meta: psnr_svd_mean / psnr_svd_std / n_images
    """
    agg_svd = []

    for i in range(len(all_svd[0])):
        atk      = all_svd[0][i]['attack']
        bers_s   = [r[i]['ber']     for r in all_svd]
        ncs_s    = [r[i]['nc']      for r in all_svd]
        verdicts = [r[i]['verdict'] for r in all_svd]

        agg_svd.append({
            'attack':       atk,
            'ber_mean':     float(np.mean(bers_s)),
            'ber_std':      float(np.std(bers_s)),
            'nc_mean':      float(np.mean(ncs_s)),
            'nc_std':       float(np.std(ncs_s)),
            'verdict_rate': sum(1 for v in verdicts if v == '복원') / len(verdicts),
        })

    base_s = max(agg_svd[0]['ber_mean'], 1e-9)
    for row in agg_svd:
        row['ber_rel'] = (0.0 if row['attack'] == 'No Attack'
                          else (row['ber_mean'] - base_s) / base_s * 100)

    meta = {
        'psnr_svd_mean': float(np.mean(psnr_svd_list)),
        'psnr_svd_std':  float(np.std(psnr_svd_list)),
        'n_images':      len(all_svd),
    }
    return agg_svd, meta


# ══════════════════════════════════════════════════════════════════════════════
# ⑤ 터미널 출력
# ══════════════════════════════════════════════════════════════════════════════

def print_table(agg_svd: list, meta: dict) -> None:

    def _judge(ber: float) -> str:
        if   ber <= BER_THRESHOLD: return "✅"
        elif ber <= 0.30:          return "⚠️ "
        return "❌ "

    W = 92
    print("\n" + "=" * W)
    print("  DWT+SVD — 26종 공격 강인성 평가")
    print(f"  평가 이미지 N={meta['n_images']}장  |  "
          f"PSNR SVD: {meta['psnr_svd_mean']:.2f}±{meta['psnr_svd_std']:.2f} dB")
    print("=" * W)
    print(f"{'Attack':<22}"
          f"{'BER':>9}{'±std':>7}{'NC':>8}{'±std':>7}{'ΔBER%':>8}"
          f"{'복원율':>8}  판정")
    print("-" * W)

    for s in agg_svd:
        rel_s = "baseline" if s['attack'] == 'No Attack' else f"{s['ber_rel']:+.1f}%"
        print(
            f"{s['attack']:<22}"
            f"{s['ber_mean']:>9.4f}{s['ber_std']:>7.4f}"
            f"{s['nc_mean']:>8.4f}{s['nc_std']:>7.4f}"
            f"{rel_s:>8}"
            f"{s['verdict_rate']*100:>7.0f}%"
            f"  {_judge(s['ber_mean'])}"
        )

    print("=" * W)
    print(f"판정: BER ≤ {BER_THRESHOLD} ✅  "
          f"BER ≤ 0.30 ⚠️   BER > 0.30 ❌  |  "
          f"ΔBER%: No Attack 대비 BER 증가율  |  복원율: 다수결 투표 복원 판정 비율")


# ══════════════════════════════════════════════════════════════════════════════
# ⑥ CSV 저장
# ══════════════════════════════════════════════════════════════════════════════

def save_csv(agg_svd: list, meta: dict, out_dir: Path) -> None:
    p = out_dir / 'robustness_sync_results.csv'
    with open(p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Attack',
                    'SVD_BER_mean', 'SVD_BER_std',
                    'SVD_NC_mean',  'SVD_NC_std',
                    'SVD_BER_rel%', 'SVD_복원율(%)'])
        for s in agg_svd:
            w.writerow([
                s['attack'],
                f"{s['ber_mean']:.6f}", f"{s['ber_std']:.6f}",
                f"{s['nc_mean']:.6f}",  f"{s['nc_std']:.6f}",
                f"{s['ber_rel']:.2f}",
                f"{s['verdict_rate']*100:.1f}",
            ])
    print(f"  ✅ 결과 CSV: {p}")

    pp = out_dir / 'psnr_summary.csv'
    with open(pp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Method', 'PSNR_mean_dB', 'PSNR_std_dB', 'N_images'])
        w.writerow(['DWT+SVD',
                    f"{meta['psnr_svd_mean']:.4f}",
                    f"{meta['psnr_svd_std']:.4f}",
                    meta['n_images']])
    print(f"  ✅ PSNR CSV: {pp}")


# ══════════════════════════════════════════════════════════════════════════════
# ⑦ PNG 그래프 저장 — BER / NC / BER 저하율 / 복원율 4-panel
# ══════════════════════════════════════════════════════════════════════════════

def _ber_color(v: float) -> str:
    return '#27AE60' if v <= BER_THRESHOLD else '#E67E22' if v <= 0.30 else '#C0392B'


def _nc_color(v: float) -> str:
    return '#27AE60' if v >= NC_THRESHOLD else '#E67E22' if v >= 0.60 else '#C0392B'


def _setup_ax(ax, x_labels, ylabel, title, ylim, thr=None, thr_label=''):
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel(ylabel, fontweight='bold')
    ax.set_title(title, fontweight='bold')
    ax.set_ylim(*ylim)
    ax.grid(axis='y', alpha=0.3)
    if thr is not None:
        ax.axhline(thr, color='dimgray', linestyle='--',
                   linewidth=1.5, alpha=0.8, label=thr_label)


def save_png_individual(agg_svd: list, meta: dict, out_dir: Path) -> None:
    """DWT+SVD — BER / NC / BER 저하율 / 복원율 4-panel (오차 막대 포함)"""
    rows   = [r for r in agg_svd if r['attack'] != 'No Attack']
    atks   = [r['attack']       for r in rows]
    bers   = np.array([r['ber_mean']     for r in rows])
    b_std  = np.array([r['ber_std']      for r in rows])
    ncs    = np.array([r['nc_mean']      for r in rows])
    n_std  = np.array([r['nc_std']       for r in rows])
    rels   = np.array([r['ber_rel']      for r in rows])
    vrates = np.array([r['verdict_rate'] for r in rows]) * 100
    x      = np.arange(len(atks))

    fig, axes = plt.subplots(4, 1, figsize=(22, 24))
    fig.suptitle(
        f'Robustness Test — DWT+SVD\n'
        f'26 Attacks | Multi-Region ({N_REGIONS}개 영역) | '
        f'N={meta["n_images"]}장  |  '
        f'PSNR: {meta["psnr_svd_mean"]:.2f} ± {meta["psnr_svd_std"]:.2f} dB',
        fontsize=13, fontweight='bold')

    # BER
    ax = axes[0]
    ax.bar(x, bers, color=[_ber_color(v) for v in bers],
           alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.errorbar(x, bers, yerr=b_std, fmt='none',
                ecolor='black', elinewidth=1.0, capsize=3)
    for xi, (v, s) in enumerate(zip(bers, b_std)):
        ax.text(xi, v + s + 0.01, f'{v:.3f}', ha='center', fontsize=6)
    _setup_ax(ax, atks, 'BER  (↓ 낮을수록 강인)', 'Bit Error Rate (mean ± std)',
              (0, 1.05), BER_THRESHOLD, f'Target BER ≤ {BER_THRESHOLD}')
    ax.legend(fontsize=8)

    # NC
    ax = axes[1]
    ax.bar(x, ncs, color=[_nc_color(v) for v in ncs],
           alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.errorbar(x, ncs, yerr=n_std, fmt='none',
                ecolor='black', elinewidth=1.0, capsize=3)
    _setup_ax(ax, atks, 'NC  (↑ 높을수록 강인)', 'Normalized Correlation (mean ± std)',
              (-0.15, 1.1), NC_THRESHOLD, f'Target NC ≥ {NC_THRESHOLD}')
    ax.legend(fontsize=8)

    # BER 상대 저하율
    ax = axes[2]
    rc   = ['#27AE60' if v <= 50 else '#E67E22' if v <= 200 else '#C0392B' for v in rels]
    bars = ax.bar(x, rels, color=rc, alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.axhline(0, color='black', linewidth=0.8)
    for bar, val in zip(bars, rels):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, f'{val:+.0f}%', ha='center', fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(atks, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('BER 증가율 (%)', fontweight='bold')
    ax.set_title('BER Relative Degradation vs No-Attack Baseline', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # 복원율
    ax    = axes[3]
    vc    = ['#27AE60' if v >= 80 else '#E67E22' if v >= 50 else '#C0392B' for v in vrates]
    vbars = ax.bar(x, vrates, color=vc, alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.axhline(80, color='dimgray', linestyle='--',
               linewidth=1.5, alpha=0.8, label='Target 복원율 ≥ 80%')
    for bar, val in zip(vbars, vrates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                min(val + 1.5, 97), f'{val:.0f}%', ha='center', fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(atks, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('복원율 (%)', fontweight='bold')
    ax.set_title('복원율 — 다수결 투표 기반 복원/손상 판정 (↑ 높을수록 강인)',
                 fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    path = out_dir / 'individual_dwt_svd.png'
    plt.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 개별 그래프 저장: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# ⑧ 메인
# ══════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DWT+SVD 워터마크 강인성 평가",
        usage="%(prog)s [-w WATERMARK] [-e {bcd,utf8}] [--dynamic]",
    )
    parser.add_argument("-w", "--watermark", default=WATERMARK_CODE,
                        help=f"삽입할 워터마크 코드 (기본: {WATERMARK_CODE})")
    parser.add_argument("-e", "--encoding", default="bcd", choices=["bcd", "utf8"],
                        help="워터마크 인코딩 방식 (기본: bcd).  bcd=숫자 전용, utf8=임의 문자열")
    parser.add_argument("--dynamic", action="store_true", default=False,
                        help=("이미지마다 '기본 코드(6자) + 순서 번호(2자리)'로 개별 워터마크 생성.\n"
                              "  BCD 모드: -w는 숫자 6자리 / UTF-8 모드: -w는 62자 이하"))
    args = parser.parse_args()

    if args.dynamic:
        if args.encoding == "bcd":
            if len(args.watermark) != 6 or not args.watermark.isdigit():
                print(f"Error: --dynamic BCD 모드에서 기본 코드는 숫자 6자리여야 합니다. "
                      f"(입력: '{args.watermark}', {len(args.watermark)}자리)")
                raise SystemExit(1)
        else:
            if len(args.watermark) > 62:
                print(f"Error: --dynamic UTF-8 모드에서 기본 코드는 62자 이하여야 합니다.")
                raise SystemExit(1)
            ok, err = validate_utf8_input(args.watermark + "01")
            if not ok:
                print(f"Error: {err}")
                raise SystemExit(1)
    else:
        ok, err = (validate_bcd_input(args.watermark) if args.encoding == "bcd"
                   else validate_utf8_input(args.watermark))
        if not ok:
            print(err)
            raise SystemExit(1)

    return args


if __name__ == "__main__":
    _args = _parse_args()

    if _args.encoding == "bcd":
        _encode_fn, _decode_fn, _enc_label = bcd_encode, bcd_decode, "BCD"
    else:
        _encode_fn, _decode_fn, _enc_label = utf8_encode, utf8_decode, "UTF-8"

    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not _args.dynamic:
        wm_bits = np.array(_encode_fn(_args.watermark), dtype=np.float64)
        nb      = len(wm_bits)

    svd_wm  = SVDWatermarker(dwt_level=DWT_LEVEL_SVD, target_psnr=TARGET_PSNR)
    attacks = build_attack_catalog()

    img_files = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif'):
        img_files.extend(INPUT_DIR.glob(ext))
    img_files = sorted(img_files)

    if RANDOM_SAMPLE and len(img_files) > MAX_IMAGES:
        random.shuffle(img_files)
        img_files = img_files[:MAX_IMAGES]

    print("=" * 70)
    print("🔐  DWT+SVD 강인성 평가")
    print("=" * 70)
    if _args.dynamic:
        print(f"  워터마크  : {_args.watermark}XX  [동적 모드 — {_enc_label} / 이미지별 순서 번호 2자리 부가]")
    else:
        print(f"  워터마크  : {_args.watermark}  →  {nb} bits ({_enc_label})")
    print(f"  평가 이미지: {len(img_files)}장 (최대 {MAX_IMAGES}장)")
    print(f"  공격      : {len(attacks)}종")
    print(f"  Region    : Multi ({N_REGIONS}개)")
    print(f"  SVD Alpha : PSNR target {TARGET_PSNR} dB")
    print(f"  출력 경로 : {OUTPUT_DIR}")
    print("=" * 70)

    all_svd       = []
    psnr_svd_list = []

    for idx, img_path in enumerate(tqdm(img_files, desc="이미지 평가"), start=1):
        if _args.dynamic:
            wm_code = _args.watermark + f"{idx:02d}"
            wm_bits = np.array(_encode_fn(wm_code), dtype=np.float64)
        else:
            wm_code = _args.watermark

        r_svd, ps = evaluate_single_image(
            img_path, svd_wm, wm_bits, attacks,
            watermark_code=wm_code,
            decode_fn=_decode_fn,
        )
        if r_svd is not None:
            all_svd.append(r_svd)
            psnr_svd_list.append(ps)

    if not all_svd:
        print("❌  유효한 평가 결과 없음. INPUT_DIR 및 이미지 확인 필요.")
        raise SystemExit(1)

    print(f"\n  유효 평가 이미지: {len(all_svd)}장")

    agg_svd, meta = aggregate_results(all_svd, psnr_svd_list)
    print_table(agg_svd, meta)

    print("\n[결과 저장 중]")
    save_csv(agg_svd, meta, OUTPUT_DIR)
    save_png_individual(agg_svd, meta, OUTPUT_DIR)

    print(f"\n{'=' * 70}")
    print(f"✅  평가 완료.  결과 저장 위치: {OUTPUT_DIR}")
    print(f"{'=' * 70}")
