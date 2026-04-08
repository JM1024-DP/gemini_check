"""
main_dwt_svd_batch.py
---------------------
DWT+SVD 워터마킹 배치 강인성 평가 진입점.
- 지정 폴더에서 랜덤 N장 선택
- 이미지마다 SVDWatermarker.run() 호출 → 개별 결과 폴더 저장
- 전체 집계: ber_nb_ak / nc_nb_ak 기준 평균 ± 표준편차 + BER 저하율
- 출력: 터미널 테이블 / CSV / PNG (BER / NC / BER저하율 3패널)

공격  : 26종 고정 (블러×4, JPEG×5, 노이즈×2, 기하×12, 색상×3)
집계  : AKAZE 보정 후 Non-blind 기준 (ber_nb_ak / nc_nb_ak)
AKAZE : run() 내부 그대로 유지

사용 예시:
    python main_dwt_svd_batch.py -i ./images -w 20260330 -n 3
    python main_dwt_svd_batch.py -i ./images -w 20260330 -n 3 -o results -p 40.0 -l 1
    python main_dwt_svd_batch.py -i ./images -w 20260330 -n 3 --max-images 10 --seed 0 --blind
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

matplotlib.use('Agg')
matplotlib.rc('font', family='Malgun Gothic')
matplotlib.rcParams['axes.unicode_minus'] = False

from svd_watermarker import SVDWatermarker


# ══════════════════════════════════════════════════════════════════════════════
# ① 32종 공격 카탈로그 (Robustness_test_svd.py 기준으로 고정)
# ══════════════════════════════════════════════════════════════════════════════

def _atk_gauss_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def _atk_median_blur(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.medianBlur(img, ksize)


def _atk_jpeg(img: np.ndarray, q: int) -> np.ndarray:
    """입력 채널 보존"""
    flag = cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, flag)


def _atk_gauss_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """float64 연산으로 노이즈 분포 정확 유지"""
    noisy = img.astype(np.float64) + np.random.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _atk_scale(img: np.ndarray, factor: float) -> np.ndarray:
    """보간법 명시 — 축소: INTER_AREA, 복원: INTER_LINEAR"""
    h, w   = img.shape[:2]
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    small  = cv2.resize(img, (int(w * factor), int(h * factor)), interpolation=interp)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _atk_rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M    = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def _atk_center_crop(img: np.ndarray, area_ratio: float) -> np.ndarray:
    """중앙 crop — 남는 면적이 원본의 area_ratio가 되도록 이미지 중심 기준으로 crop.
    crop_h = h * sqrt(area_ratio),  crop_w = w * sqrt(area_ratio)
    → crop 면적 ≈ area_ratio × (h × w),  crop 중심 = 이미지 중심
    resize 없이 crop된 크기 그대로 반환 (이미지 크기 변함)
    """
    h, w    = img.shape[:2]
    crop_h  = int(h * np.sqrt(area_ratio))
    crop_w  = int(w * np.sqrt(area_ratio))
    y_start = (h - crop_h) // 2
    x_start = (w - crop_w) // 2
    return img[y_start:y_start + crop_h, x_start:x_start + crop_w]


def _atk_random_crop(img: np.ndarray, area_ratio: float) -> np.ndarray:
    """랜덤 중심 crop — 남는 면적이 원본의 area_ratio, crop 4변이 원본 경계에 닿지 않도록 random 중심 설정.
    crop_h = h * sqrt(area_ratio),  crop_w = w * sqrt(area_ratio)
    → crop 면적 ≈ area_ratio × (h × w)
    경계 비접촉 조건: y_start ∈ [1, h-crop_h-1],  x_start ∈ [1, w-crop_w-1]
    여유 픽셀이 부족할 경우 중심 crop으로 fallback
    전역 seed(np.random.seed)에 연동되어 재현 가능
    """
    h, w   = img.shape[:2]
    crop_h = int(h * np.sqrt(area_ratio))
    crop_w = int(w * np.sqrt(area_ratio))
    # 경계에 닿지 않으려면 양쪽에 최소 1픽셀 여유가 필요
    margin_y = h - crop_h   # 사용 가능한 y 이동량 (전체)
    margin_x = w - crop_w   # 사용 가능한 x 이동량 (전체)
    if margin_y >= 2:
        y_start = np.random.randint(1, margin_y)   # [1, margin_y-1] → 상·하 경계 비접촉
    else:
        y_start = (h - crop_h) // 2                # 여유 없으면 중앙 fallback
    if margin_x >= 2:
        x_start = np.random.randint(1, margin_x)   # [1, margin_x-1] → 좌·우 경계 비접촉
    else:
        x_start = (w - crop_w) // 2                # 여유 없으면 중앙 fallback
    return img[y_start:y_start + crop_h, x_start:x_start + crop_w]


def _atk_brightness(img: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(img.astype(np.float64) + delta, 0, 255).astype(np.uint8)


def _atk_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    arr  = img.astype(np.float64)
    mean = arr.mean()
    return np.clip(mean + factor * (arr - mean), 0, 255).astype(np.uint8)


def build_attack_catalog() -> dict:
    """Robustness_test_svd.py 기준 26종 공격 카탈로그 (고정)"""
    return {
        # 블러 (4종)
        'GaussBlur_3x3':  lambda i: _atk_gauss_blur(i, 3),
        'GaussBlur_5x5':  lambda i: _atk_gauss_blur(i, 5),
        'MedianBlur_3x3': lambda i: _atk_median_blur(i, 3),
        'MedianBlur_5x5': lambda i: _atk_median_blur(i, 5),
        # JPEG (5종)
        'JPEG_Q10':       lambda i: _atk_jpeg(i, 10),
        'JPEG_Q30':       lambda i: _atk_jpeg(i, 30),
        'JPEG_Q50':       lambda i: _atk_jpeg(i, 50),
        'JPEG_Q70':       lambda i: _atk_jpeg(i, 70),
        'JPEG_Q90':       lambda i: _atk_jpeg(i, 90),
        # 노이즈 (2종)
        'GaussNoise_s5':  lambda i: _atk_gauss_noise(i, 5),
        'GaussNoise_s10': lambda i: _atk_gauss_noise(i, 10),
        # 기하 (12종)
        'Scale_0.5x':     lambda i: _atk_scale(i, 0.5),
        'Scale_0.75x':    lambda i: _atk_scale(i, 0.75),
        'Scale_1.25x':    lambda i: _atk_scale(i, 1.25),
        'Scale_1.5x':     lambda i: _atk_scale(i, 1.5),
        'Rotate_30':      lambda i: _atk_rotate(i,  30),
        'Rotate_70':      lambda i: _atk_rotate(i,  70),
        'Rotate_-30':     lambda i: _atk_rotate(i, -30),
        'Rotate_-70':     lambda i: _atk_rotate(i, -70),
        'CenterCrop_80%': lambda i: _atk_center_crop(i, 0.80),
        'CenterCrop_50%': lambda i: _atk_center_crop(i, 0.50),
        'RandomCrop_80%': lambda i: _atk_random_crop(i, 0.80),
        'RandomCrop_50%': lambda i: _atk_random_crop(i, 0.50),
        # 색상 (3종)
        'Brightness_+30': lambda i: _atk_brightness(i,  30),
        'Brightness_-30': lambda i: _atk_brightness(i, -30),
        'Contrast_x1.5':  lambda i: _atk_contrast(i, 1.5),
    }


# AKAZE 기하학적 공격 마킹용 집합 (run() geo_set 인자로 전달)
GEO_ATTACKS = {
    'Scale_0.5x', 'Scale_0.75x', 'Scale_1.25x', 'Scale_1.5x',
    'Rotate_30', 'Rotate_70', 'Rotate_-30', 'Rotate_-70',
    'CenterCrop_80%', 'CenterCrop_50%',
    'RandomCrop_80%', 'RandomCrop_50%',
}


# ══════════════════════════════════════════════════════════════════════════════
# ② 집계 판정 기준
# ══════════════════════════════════════════════════════════════════════════════
BER_THRESHOLD = 0.15   # ≤ 이면 강인성 통과
NC_THRESHOLD  = 0.85   # ≥ 이면 강인성 통과


# ══════════════════════════════════════════════════════════════════════════════
# ③ 다중 이미지 결과 집계
#    기준: ber_nb_ak / nc_nb_ak (AKAZE 보정 후, Non-blind)
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_results(all_results: list) -> list:
    """
    Parameters
    ----------
    all_results : List[List[dict]]
        이미지마다 svd_wm.run()이 반환한 results 리스트의 목록

    Returns
    -------
    agg : List[dict]
        attack별 집계 — ber_mean / ber_std / nc_mean / nc_std / ber_rel(%) / verdict_rate
    """
    n_entries = len(all_results[0])
    agg = []

    for i in range(n_entries):
        atk      = all_results[0][i]['attack']
        bers     = [r[i]['ber_nb_ak']                   for r in all_results]
        ncs      = [r[i]['nc_nb_ak']                    for r in all_results]
        verdicts = [r[i].get('verdict_nb_ak', '손상')   for r in all_results]

        verdict_rate = sum(1 for v in verdicts if v == '복원') / len(verdicts)

        agg.append({
            'attack':       atk,
            'ber_mean':     float(np.mean(bers)),
            'ber_std':      float(np.std(bers)),
            'nc_mean':      float(np.mean(ncs)),
            'nc_std':       float(np.std(ncs)),
            'verdict_rate': verdict_rate,
        })

    # No Attack 기준선(index 0) 대비 BER 상대 저하율
    # base ≈ 0 이면 상대 비율이 수십억%로 발산 → 절대 BER(%) 로 대체
    base = agg[0]['ber_mean']
    base_is_zero = base < 1e-6
    for row in agg:
        if row['attack'] == 'No Attack':
            row['ber_rel'] = 0.0
        elif base_is_zero:
            # 기준선이 사실상 0 → 상대 비율 무의미, 절대 BER 값을 % 단위로 표시
            row['ber_rel'] = row['ber_mean'] * 100
        else:
            row['ber_rel'] = (row['ber_mean'] - base) / base * 100

    return agg


# ══════════════════════════════════════════════════════════════════════════════
# ④ 터미널 출력
# ══════════════════════════════════════════════════════════════════════════════

def print_table(agg: list, n_images: int,
                psnr_mean: float, psnr_std: float) -> None:

    def _judge(ber: float) -> str:
        if   ber <= BER_THRESHOLD: return "✅"
        elif ber <= 0.30:          return "⚠️ "
        return "❌ "

    base_is_zero = agg[0]['ber_mean'] < 1e-6

    W = 93
    print("\n" + "=" * W)
    print("  DWT+SVD 배치 강인성 평가 — 집계 결과")
    print(f"  집계 기준: ber_nb_ak / nc_nb_ak  (AKAZE 보정 후, Non-blind)")
    print(f"  평가 이미지 N={n_images}장  |  "
          f"PSNR: {psnr_mean:.2f} ± {psnr_std:.2f} dB")
    if base_is_zero:
        print("  ※ No Attack BER ≈ 0 → ΔBER% 는 절대 BER(%) 표시 (상대 비율 무의미)")
    print("=" * W)
    print(f"{'Attack':<22}{'BER':>9}{'±std':>7}{'NC':>8}{'±std':>7}{'ΔBER%':>8}{'복원율':>8}  판정")
    print("-" * W)

    for row in agg:
        if row['attack'] == 'No Attack':
            rel = "baseline"
        elif base_is_zero:
            rel = f"{row['ber_rel']:+.2f}%"
        else:
            rel = f"{row['ber_rel']:+.1f}%"
        vrate = f"{row['verdict_rate']*100:.0f}%"
        print(
            f"{row['attack']:<22}"
            f"{row['ber_mean']:>9.4f}{row['ber_std']:>7.4f}"
            f"{row['nc_mean']:>8.4f}{row['nc_std']:>7.4f}"
            f"{rel:>8}{vrate:>8}  {_judge(row['ber_mean'])}"
        )

    print("=" * W)
    if base_is_zero:
        print(f"판정: BER ≤ {BER_THRESHOLD} ✅  "
              f"BER ≤ 0.30 ⚠️   BER > 0.30 ❌  |  "
              f"ΔBER%: 절대 BER(%) [No Attack BER=0]  |  복원율: 다수결 투표 복원/손상 판정 비율")
    else:
        print(f"판정: BER ≤ {BER_THRESHOLD} ✅  "
              f"BER ≤ 0.30 ⚠️   BER > 0.30 ❌  |  "
              f"ΔBER%: No Attack 대비 BER 증가율  |  복원율: 다수결 투표 복원/손상 판정 비율")


# ══════════════════════════════════════════════════════════════════════════════
# ⑤ CSV 저장
# ══════════════════════════════════════════════════════════════════════════════

def save_csv(agg: list, n_images: int,
             psnr_mean: float, psnr_std: float,
             out_dir: Path) -> None:
    base_is_zero = agg[0]['ber_mean'] < 1e-6
    ber_rel_header = 'BER_abs%' if base_is_zero else 'BER_rel%'
    # ── 주 결과 ──────────────────────────────────────────────────────────────
    p = out_dir / 'batch_robustness_results.csv'
    with open(p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Attack',
                    'BER_mean', 'BER_std',
                    'NC_mean',  'NC_std',
                    ber_rel_header,
                    '복원율(%)'])
        for row in agg:
            w.writerow([
                row['attack'],
                f"{row['ber_mean']:.6f}", f"{row['ber_std']:.6f}",
                f"{row['nc_mean']:.6f}",  f"{row['nc_std']:.6f}",
                f"{row['ber_rel']:.2f}",
                f"{row['verdict_rate']*100:.1f}",
            ])
    print(f"  ✅ 결과 CSV : {p}")

    # ── PSNR 요약 ─────────────────────────────────────────────────────────────
    pp = out_dir / 'batch_psnr_summary.csv'
    with open(pp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Method', 'PSNR_mean_dB', 'PSNR_std_dB', 'N_images'])
        w.writerow(['DWT+SVD',
                    f"{psnr_mean:.4f}",
                    f"{psnr_std:.4f}",
                    n_images])
    print(f"  ✅ PSNR CSV : {pp}")


# ══════════════════════════════════════════════════════════════════════════════
# ⑥ 이미지 × 공격 단위 상세 CSV
# ══════════════════════════════════════════════════════════════════════════════

def save_detail_csv(all_results: list, img_names: list, out_dir: Path) -> None:
    """
    이미지 × 공격 조합별 BER / NC 원시 데이터 CSV 저장.

    Parameters
    ----------
    all_results : List[List[dict]]   run() 반환값 목록 (이미지 수 × 공격 수)
    img_names   : List[str]          all_results 와 1:1 대응하는 파일명 목록
    out_dir     : Path               저장 경로
    """
    p = out_dir / 'detail_ber_nc.csv'
    with open(p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['image', 'attack', 'BER_nb_ak', 'NC_nb_ak', 'verdict_nb_ak'])
        for img_name, results in zip(img_names, all_results):
            for r in results:
                w.writerow([
                    img_name,
                    r['attack'],
                    f"{r['ber_nb_ak']:.6f}",
                    f"{r['nc_nb_ak']:.6f}",
                    r.get('verdict_nb_ak', ''),
                ])
    print(f"  ✅ 상세 CSV : {p}")


# ══════════════════════════════════════════════════════════════════════════════
# ⑦ PNG 집계 그래프 — BER / NC / BER저하율 / 복원율  4패널
# ══════════════════════════════════════════════════════════════════════════════

def _ber_color(v: float) -> str:
    return '#27AE60' if v <= BER_THRESHOLD else '#E67E22' if v <= 0.30 else '#C0392B'


def _nc_color(v: float) -> str:
    return '#27AE60' if v >= NC_THRESHOLD else '#E67E22' if v >= 0.60 else '#C0392B'


def _setup_ax(ax, x_labels, ylabel, title, ylim,
              thr=None, thr_label='') -> None:
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=12)
    ax.set_ylabel(ylabel, fontweight='bold', fontsize=15)
    ax.set_title(title, fontweight='bold', fontsize=16)
    ax.tick_params(axis='y', labelsize=13)
    ax.set_ylim(*ylim)
    ax.grid(axis='y', alpha=0.3)
    if thr is not None:
        ax.axhline(thr, color='dimgray', linestyle='--',
                   linewidth=1.5, alpha=0.8, label=thr_label)


def save_png(agg: list, n_images: int, n_regions: int,
             psnr_mean: float, psnr_std: float,
             out_dir: Path) -> None:
    """BER / NC / BER저하율 / 복원율  4패널 집계 그래프 저장"""
    rows    = [r for r in agg if r['attack'] != 'No Attack']
    attacks = [r['attack']       for r in rows]
    bers    = np.array([r['ber_mean']     for r in rows])
    b_std   = np.array([r['ber_std']      for r in rows])
    ncs     = np.array([r['nc_mean']      for r in rows])
    n_std   = np.array([r['nc_std']       for r in rows])
    rels    = np.array([r['ber_rel']      for r in rows])
    vrates  = np.array([r['verdict_rate'] for r in rows]) * 100   # % 변환
    x       = np.arange(len(attacks))

    fig, axes = plt.subplots(4, 1, figsize=(22, 24))
    fig.suptitle(
        f'Robustness Test — DWT+SVD  (AKAZE 보정 후, Non-blind)\n'
        f'26 Attacks | Multi-Region ({n_regions}개 영역) | '
        f'N={n_images}장  |  '
        f'PSNR: {psnr_mean:.2f} ± {psnr_std:.2f} dB',
        fontsize=16, fontweight='bold')

    # ── BER ──────────────────────────────────────────────────────────────────
    ax = axes[0]
    bc = [_ber_color(v) for v in bers]
    ax.bar(x, bers, color=bc, alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.errorbar(x, bers, yerr=b_std, fmt='none',
                ecolor='black', elinewidth=1.0, capsize=3)
    for xi, (v, s) in enumerate(zip(bers, b_std)):
        ax.text(xi, v + s + 0.01, f'{v:.3f}', ha='center', fontsize=12)
    _setup_ax(ax, attacks,
              'BER  (↓ 낮을수록 강인)',
              'Bit Error Rate (mean ± std)  [ber_nb_ak]',
              (0, 1.05), BER_THRESHOLD, f'Target BER ≤ {BER_THRESHOLD}')
    ax.legend(fontsize=14)

    # ── NC ───────────────────────────────────────────────────────────────────
    ax = axes[1]
    nc_colors = [_nc_color(v) for v in ncs]
    ax.bar(x, ncs, color=nc_colors, alpha=0.85, edgecolor='black', linewidth=0.4)
    ax.errorbar(x, ncs, yerr=n_std, fmt='none',
                ecolor='black', elinewidth=1.0, capsize=3)
    _setup_ax(ax, attacks,
              'NC  (↑ 높을수록 강인)',
              'Normalized Correlation (mean ± std)  [nc_nb_ak]',
              (-0.15, 1.1), NC_THRESHOLD, f'Target NC ≥ {NC_THRESHOLD}')
    ax.legend(fontsize=14)

    # ── BER 상대 저하율 ───────────────────────────────────────────────────────
    ax = axes[2]
    rc = ['#27AE60' if v <= 50 else '#E67E22' if v <= 200 else '#C0392B'
          for v in rels]
    bars = ax.bar(x, rels, color=rc, alpha=0.85,
                  edgecolor='black', linewidth=0.4)
    ax.axhline(0, color='black', linewidth=0.8)
    for bar, val in zip(bars, rels):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, f'{val:+.0f}%',
                ha='center', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=45, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.set_ylabel('BER 증가율 (%)', fontweight='bold', fontsize=15)
    ax.set_title('BER Relative Degradation vs No-Attack Baseline',
                 fontweight='bold', fontsize=16)
    ax.grid(axis='y', alpha=0.3)

    # ── 복원율 (다수결 투표 판정) ─────────────────────────────────────────────
    ax = axes[3]
    vc = ['#27AE60' if v >= 80 else '#E67E22' if v >= 50 else '#C0392B'
          for v in vrates]
    vbars = ax.bar(x, vrates, color=vc, alpha=0.85,
                   edgecolor='black', linewidth=0.4)
    ax.axhline(80, color='dimgray', linestyle='--',
               linewidth=1.5, alpha=0.8, label='Target 복원율 ≥ 80%')
    for bar, val in zip(vbars, vrates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                min(val + 1.5, 97), f'{val:.0f}%',
                ha='center', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=45, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.set_ylabel('복원율 (%)', fontweight='bold', fontsize=15)
    ax.set_title('복원율 — 다수결 투표 기반 복원/손상 판정  [verdict_nb_ak]  (↑ 높을수록 강인)',
                 fontweight='bold', fontsize=16)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=14)

    plt.tight_layout()
    path = out_dir / 'batch_robustness_summary.png'
    plt.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 집계 그래프: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# ⑦ CLI 파싱
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DWT+SVD 배치 강인성 평가 — 폴더에서 랜덤 N장 선택 후 집계",
        usage=("%(prog)s -i IMAGE_DIR -w WATERMARK -n N_REGIONS "
               "[-e {bcd,utf8}] [-o OUTPUT] [-p PSNR] [-l {1,2}] [--max-images N] [--seed S]"),
    )

    # ── 필수 인수 ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "-i", "--input-dir",
        required=True,
        metavar="IMAGE_DIR",
        help="평가할 이미지가 담긴 폴더 경로",
    )
    parser.add_argument(
        "-w", "--watermark",
        required=True,
        help="삽입할 워터마크 코드 (BCD: 숫자만, UTF-8: 임의 문자열)",
    )
    parser.add_argument(
        "-n", "--n-regions",
        type=int,
        required=True,
        help="워터마크 삽입 영역 수 (예: -n 3)",
    )

    # ── 선택 옵션 ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "-e", "--encoding",
        default="bcd",
        choices=["bcd", "utf8"],
        help="워터마크 인코딩 방식 (기본: bcd).  bcd=숫자 전용, utf8=임의 문자열",
    )
    parser.add_argument(
        "-o", "--output",
        default="robustness_sync_results",
        help="결과 저장 최상위 디렉터리 (기본: robustness_sync_results)",
    )
    parser.add_argument(
        "-p", "--psnr",
        type=float,
        default=40.0,
        help="목표 PSNR dB (기본: 40.0)",
    )
    parser.add_argument(
        "-l", "--level",
        type=int,
        default=1,
        choices=[1, 2],
        help="DWT 분해 레벨 (기본: 1)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=20,
        help="폴더에서 랜덤 선택할 최대 이미지 수 (기본: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="랜덤 시드 (기본: 42)",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        default=False,
        help="개별 run() 리포트에 Blind 추출 결과도 포함 (집계는 항상 ber_nb_ak 기준)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        default=False,
        help=(
            "이미지마다 '기본 코드 + 순서 번호(2자리)'로 개별 워터마크 생성.\n"
            "  BCD  예시: -w 9306 --dynamic     →  이미지1=930601, 이미지2=930602, ...\n"
            "  BCD  예시: -w 930616 --dynamic   →  이미지1=93061601, 이미지2=93061602, ...\n"
            "  UTF-8 예시: -w HelloW --dynamic  →  이미지1=HelloW01, 이미지2=HelloW02, ...\n"
            "  BCD 모드일 때 -w는 숫자(자릿수 자유), UTF-8 모드일 때 -w는 62자 이하여야 합니다."
        ),
    )

    args = parser.parse_args()

    # ── 인코딩별 워터마크 입력 검증 ───────────────────────────────────────────
    if args.dynamic:
        # --dynamic: 기본 코드 길이 검증 (순서 번호 2자리 추가 예정)
        if args.encoding == "bcd":
            if not args.watermark.isdigit() or len(args.watermark) < 1:
                parser.error(
                    f"--dynamic BCD 모드에서 기본 코드는 숫자(자릿수 자유)여야 합니다. "
                    f"(입력: '{args.watermark}')"
                )
        else:  # utf8
            if len(args.watermark) > 62:
                parser.error(
                    f"--dynamic UTF-8 모드에서 기본 코드는 62자 이하여야 합니다 "
                    f"(순서 번호 2자리 추가 후 최대 64자). "
                    f"(입력: {len(args.watermark)}자)"
                )
            from utf8 import validate_utf8_input
            ok, err = validate_utf8_input(args.watermark + "01")
            if not ok:
                parser.error(f"--dynamic: 생성될 코드가 UTF-8 검증 실패 — {err}")
    else:
        # 기존 고정 코드 검증
        if args.encoding == "bcd":
            from bcd import validate_bcd_input
            ok, err = validate_bcd_input(args.watermark)
            if not ok:
                parser.error(err)
        else:  # utf8
            from utf8 import validate_utf8_input
            ok, err = validate_utf8_input(args.watermark)
            if not ok:
                parser.error(err)

    if args.n_regions < 1:
        parser.error(f"--n-regions는 1 이상이어야 합니다: {args.n_regions}")
    if args.max_images < 1:
        parser.error(f"--max-images는 1 이상이어야 합니다: {args.max_images}")

    return args


# ══════════════════════════════════════════════════════════════════════════════
# ⑧ 메인
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 이미지 수집 ───────────────────────────────────────────────────────────
    img_files = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif'):
        img_files.extend(input_dir.glob(ext))
    img_files = sorted(img_files)

    if not img_files:
        print(f"❌  이미지를 찾을 수 없습니다: {input_dir}")
        raise SystemExit(1)

    # ── 랜덤 샘플링 ───────────────────────────────────────────────────────────
    if len(img_files) > args.max_images:
        random.shuffle(img_files)
        img_files = img_files[:args.max_images]

    # ── 공격 카탈로그 (32종 고정) ─────────────────────────────────────────────
    attacks = build_attack_catalog()

    print("=" * 70)
    print("🔐  DWT+SVD 배치 강인성 평가  (AKAZE 보정 포함)")
    print("=" * 70)
    if args.dynamic:
        print(f"  워터마크    : {args.watermark}XX  [동적 모드 — {args.encoding.upper()} / 기본 {len(args.watermark)}자리 + 순서 번호 2자리]")
    else:
        print(f"  워터마크    : {args.watermark}  [{args.encoding.upper()} 인코딩]")
    print(f"  평가 이미지 : {len(img_files)}장  (최대 {args.max_images}장, seed={args.seed})")
    print(f"  공격 세트   : {len(attacks)}종  "
          f"(블러×4 / JPEG×5 / 노이즈×2 / 기하×12 / 색상×3)")
    print(f"  Region      : {args.n_regions}개")
    print(f"  DWT Level   : {args.level}  |  PSNR target: {args.psnr} dB")
    print(f"  집계 기준   : ber_nb_ak / nc_nb_ak  (AKAZE 보정 후, Non-blind)")
    print(f"  출력 경로   : {output_dir}")
    print("=" * 70)

    svd_wm = SVDWatermarker(dwt_level=args.level, target_psnr=args.psnr)

    # ── 이미지별 run() 호출 ───────────────────────────────────────────────────
    all_results = []   # List[List[dict]]
    img_names   = []   # all_results 와 1:1 대응하는 파일명 목록
    psnr_list   = []   # 이미지별 No-Attack PSNR

    for idx, img_path in enumerate(tqdm(img_files, desc="이미지 평가"), start=1):

        # 개별 출력 폴더: output_dir/001_imagename/
        img_out = output_dir / f"{idx:03d}_{img_path.stem}"
        img_out.mkdir(parents=True, exist_ok=True)

        # ── 워터마크 코드 결정 ─────────────────────────────────────────────
        wm_code = args.watermark + f"{idx:02d}" if args.dynamic else args.watermark

        print(f"\n[{idx:>3}/{len(img_files)}] {img_path.name}"
              + (f"  →  워터마크: {wm_code}" if args.dynamic else ""))

        results = svd_wm.run(
            image_path     = str(img_path),
            output_dir     = str(img_out),
            watermark_code = wm_code,
            attack_catalog = attacks,
            geo_set        = GEO_ATTACKS,
            include_blind  = args.blind,
            n_regions      = args.n_regions,
            encoding       = args.encoding,
        )

        if not results:
            print(f"  [SKIP] 처리 실패: {img_path.name}")
            continue

        # No Attack 엔트리에서 PSNR 수집
        no_atk = next((r for r in results if r['attack'] == 'No Attack'), None)
        if no_atk:
            psnr_list.append(float(no_atk.get('psnr', 0.0)))

        all_results.append(results)
        img_names.append(img_path.name)

    # ── 유효 결과 확인 ────────────────────────────────────────────────────────
    if not all_results:
        print("❌  유효한 평가 결과 없음. INPUT_DIR 및 이미지 확인 필요.")
        raise SystemExit(1)

    n_images  = len(all_results)
    psnr_mean = float(np.mean(psnr_list)) if psnr_list else 0.0
    psnr_std  = float(np.std(psnr_list))  if psnr_list else 0.0

    print(f"\n  유효 평가 이미지: {n_images}장")

    # ── 전체 집계 ─────────────────────────────────────────────────────────────
    agg = aggregate_results(all_results)

    # ── 출력 ──────────────────────────────────────────────────────────────────
    print_table(agg, n_images, psnr_mean, psnr_std)

    print("\n[집계 결과 저장 중]")
    save_csv(agg, n_images, psnr_mean, psnr_std, output_dir)
    save_detail_csv(all_results, img_names, output_dir)
    save_png(agg, n_images, args.n_regions, psnr_mean, psnr_std, output_dir)

    print(f"\n{'=' * 70}")
    print(f"✅  배치 평가 완료.")
    print(f"    개별 폴더 : {output_dir}/001_<name>/ ~ {n_images:03d}_<name>/")
    print(f"    집계 CSV  : {output_dir}/batch_robustness_results.csv")
    print(f"    상세 CSV  : {output_dir}/detail_ber_nc.csv")
    print(f"    집계 PNG  : {output_dir}/batch_robustness_summary.png")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
