"""
visualizer.py
-------------
워터마크 실험 결과 시각화 함수 모음 (matplotlib)
method 파라미터로 DWT / DWT+SVD 타이틀 구분
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from attacks import GEO_ATTACKS


def save_entropy_map(
    entropy_map: np.ndarray,
    output_dir: str,
    method: str = "DWT",
) -> None:
    """엔트로피 맵을 히트맵으로 저장"""
    plt.figure(figsize=(10, 6))
    plt.imshow(entropy_map, cmap='hot')
    plt.colorbar(label='Entropy')
    plt.title(f'Entropy Map ({method})')
    plt.savefig(
        os.path.join(output_dir, 'entropy_map.png'),
        dpi=150, bbox_inches='tight',
    )
    plt.close()


def save_embedding_regions(
    img: np.ndarray,
    regions: list,
    output_dir: str,
) -> None:
    """임베딩 영역을 원본 이미지 위에 시각화하여 저장"""
    vis = img.copy()
    for y, x, bh, bw, ent in regions:
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(
            vis, f"{ent:.1f}", (x + 2, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1,
        )
    cv2.imwrite(os.path.join(output_dir, 'embedding_regions.png'), vis)


def save_akaze_improvement(
    results: list,
    output_dir: str,
    method: str = "DWT",
    geo_set: set | None = None,
) -> None:
    """기하학적 공격에 대한 AKAZE 보정 전/후 BER·NC 비교 바 차트 저장"""
    active_geo = geo_set if geo_set is not None else GEO_ATTACKS
    geo_r = [r for r in results if r['attack'] in active_geo]
    if not geo_r:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    nm = [r['attack'] for r in geo_r]
    xp = np.arange(len(nm))
    w  = 0.35

    ax = axes[0]
    ax.bar(xp - w / 2, [r['ber_nb']    for r in geo_r], w, label='Without AKAZE', color='#EF5350', alpha=0.85)
    ax.bar(xp + w / 2, [r['ber_nb_ak'] for r in geo_r], w, label='With AKAZE',    color='#43A047', alpha=0.85)
    ax.set_ylabel('BER', fontsize=15)
    ax.set_title(f'Geometric Attacks BER (NB)\n{method}: Without vs With AKAZE', fontweight='bold', fontsize=16)
    ax.set_xticks(xp)
    ax.set_xticklabels(nm, rotation=30, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.legend(fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    ax.bar(xp - w / 2, [r['nc_nb']    for r in geo_r], w, label='Without AKAZE', color='#EF5350', alpha=0.85)
    ax.bar(xp + w / 2, [r['nc_nb_ak'] for r in geo_r], w, label='With AKAZE',    color='#43A047', alpha=0.85)
    ax.set_ylabel('NC', fontsize=15)
    ax.set_title(f'Geometric Attacks NC (NB)\n{method}: Without vs With AKAZE', fontweight='bold', fontsize=16)
    ax.set_xticks(xp)
    ax.set_xticklabels(nm, rotation=30, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.legend(fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'akaze_improvement.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_full_analysis(
    img: np.ndarray,
    wm_img: np.ndarray,
    results: list,
    alpha: float,
    pv: float,
    sv: float,
    embedded: list,
    output_dir: str,
    method: str = "DWT",
    filename: str = "analysis_dwt.png",
    include_blind: bool = False,
) -> None:
    """BER·NC 전체 공격 요약 + Diff·워터마크 이미지 4분할 차트 저장
    include_blind=True 시 Blind 결과 바를 추가로 표시."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    an_ = [r['attack'] for r in results]
    xp  = np.arange(len(an_))
    wd  = 0.25

    ax = axes[0, 0]
    ax.bar(xp - wd, [r['ber_nb']    for r in results], wd, label='No AKAZE(NB)',  color='#EF5350', alpha=0.8)
    ax.bar(xp,      [r['ber_nb_ak'] for r in results], wd, label='AKAZE(NB)',     color='#43A047', alpha=0.8)
    if include_blind:
        ax.bar(xp + wd, [r.get('ber_b_ak', 0) for r in results], wd, label='AKAZE(Blind)', color='#FFA726', alpha=0.8)
    ax.set_ylabel('BER', fontsize=15)
    ax.set_title(f'BER: All Attacks ({method} + AKAZE)', fontweight='bold', fontsize=16)
    ax.set_xticks(xp)
    ax.set_xticklabels(an_, rotation=45, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.legend(fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[0, 1]
    ax.bar(xp - wd, [r['nc_nb']    for r in results], wd, label='No AKAZE(NB)',  color='#EF5350', alpha=0.8)
    ax.bar(xp,      [r['nc_nb_ak'] for r in results], wd, label='AKAZE(NB)',     color='#43A047', alpha=0.8)
    if include_blind:
        ax.bar(xp + wd, [r.get('nc_b_ak', 0) for r in results], wd, label='AKAZE(Blind)', color='#FFA726', alpha=0.8)
    ax.set_ylabel('NC', fontsize=15)
    ax.set_title(f'NC: All Attacks ({method} + AKAZE)', fontweight='bold', fontsize=16)
    ax.set_xticks(xp)
    ax.set_xticklabels(an_, rotation=45, ha='right', fontsize=12)
    ax.tick_params(axis='y', labelsize=13)
    ax.legend(fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1, 0]
    diff = np.clip(cv2.absdiff(img, wm_img).astype(float) * 10, 0, 255).astype(np.uint8)
    ax.imshow(cv2.cvtColor(diff, cv2.COLOR_BGR2RGB) if len(diff.shape) == 3 else diff)
    ax.set_title(f'Diff ×10 | PSNR={pv:.2f} dB  SSIM={sv:.4f}')
    ax.axis('off')

    ax = axes[1, 1]
    ax.imshow(cv2.cvtColor(wm_img, cv2.COLOR_BGR2RGB) if len(wm_img.shape) == 3 else wm_img)
    ax.set_title(f'Watermarked (alpha={alpha:.4f}, {len(embedded)} regions)')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()


def save_attack_charts(
    results: list,
    output_dir: str,
    method: str = "DWT",
) -> None:
    """공격별 BER·NC·복원율 차트 2개 저장.

    생성 파일:
      - attack_no_akaze.png  : No AKAZE(NB) 결과
      - attack_akaze.png     : AKAZE(NB) 결과
    각 파일은 BER(좌) / NC(중) / 복원율(우) 3패널 구성.
    """

    def _verdict_val(v: str) -> float:
        """'복원' → 1.0, '손상' → 0.0"""
        return 1.0 if v == '복원' else 0.0

    def _verdict_color(v: float) -> str:
        return '#27AE60' if v >= 1.0 else '#C0392B'

    def _draw(ax_ber, ax_nc, ax_vrd, names, ber_vals, nc_vals, vrd_vals, title_prefix):
        xp = np.arange(len(names))

        # ── BER ──
        bars = ax_ber.bar(xp, ber_vals, color='#EF5350', alpha=0.85, width=0.6)
        for bar, v in zip(bars, ber_vals):
            ax_ber.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=12,
            )
        ax_ber.set_ylim(0, 1.0)
        ax_ber.set_ylabel('BER', fontsize=15)
        ax_ber.set_title(f'{title_prefix} — BER ({method})', fontweight='bold', fontsize=16)
        ax_ber.set_xticks(xp)
        ax_ber.set_xticklabels(names, rotation=40, ha='right', fontsize=12)
        ax_ber.tick_params(axis='y', labelsize=13)
        ax_ber.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        ax_ber.grid(axis='y', alpha=0.3)

        # ── NC ──
        bars = ax_nc.bar(xp, nc_vals, color='#43A047', alpha=0.85, width=0.6)
        for bar, v in zip(bars, nc_vals):
            ax_nc.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=12,
            )
        ax_nc.set_ylim(-0.4, 1.15)
        ax_nc.set_ylabel('NC', fontsize=15)
        ax_nc.set_title(f'{title_prefix} — NC ({method})', fontweight='bold', fontsize=16)
        ax_nc.set_xticks(xp)
        ax_nc.set_xticklabels(names, rotation=40, ha='right', fontsize=12)
        ax_nc.tick_params(axis='y', labelsize=13)
        ax_nc.axhline(1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        ax_nc.grid(axis='y', alpha=0.3)

        # ── 복원율 (단일 이미지 — 복원=1 / 손상=0) ──
        vc = [_verdict_color(v) for v in vrd_vals]
        bars = ax_vrd.bar(xp, vrd_vals, color=vc, alpha=0.85, width=0.6)
        for bar, v in zip(bars, vrd_vals):
            label = '복원' if v >= 1.0 else '손상'
            ax_vrd.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                label, ha='center', va='bottom', fontsize=12,
            )
        ax_vrd.set_ylim(0, 1.3)
        ax_vrd.set_yticks([0, 1])
        ax_vrd.set_yticklabels(['손상', '복원'], fontsize=13)
        ax_vrd.set_ylabel('투표 판정', fontsize=15)
        ax_vrd.set_title(f'{title_prefix} — 복원/손상 ({method})', fontweight='bold', fontsize=16)
        ax_vrd.set_xticks(xp)
        ax_vrd.set_xticklabels(names, rotation=40, ha='right', fontsize=12)
        ax_vrd.grid(axis='y', alpha=0.3)

    names = [r['attack'] for r in results]

    # ── No AKAZE (NB) ──
    fig, (ax_ber, ax_nc, ax_vrd) = plt.subplots(
        1, 3, figsize=(max(20, len(names) * 1.0), 6))
    _draw(
        ax_ber, ax_nc, ax_vrd, names,
        [r['ber_nb']     for r in results],
        [r['nc_nb']      for r in results],
        [_verdict_val(r.get('verdict_nb', '손상')) for r in results],
        'No AKAZE (Non-Blind)',
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'attack_no_akaze.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ── AKAZE (NB) ──
    fig, (ax_ber, ax_nc, ax_vrd) = plt.subplots(
        1, 3, figsize=(max(20, len(names) * 1.0), 6))
    _draw(
        ax_ber, ax_nc, ax_vrd, names,
        [r.get('ber_nb_ak', r['ber_nb'])                              for r in results],
        [r.get('nc_nb_ak',  r['nc_nb'])                               for r in results],
        [_verdict_val(r.get('verdict_nb_ak', r.get('verdict_nb', '손상'))) for r in results],
        'AKAZE (Non-Blind)',
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'attack_akaze.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_compare(
    img: np.ndarray,
    wm_img: np.ndarray,
    alpha: float,
    pv: float,
    sv: float,
    output_dir: str,
    method: str = "DWT",
) -> None:
    """
    원본 / 워터마크 / Diff×10 세 이미지를 나란히 비교하는 단독 PNG 저장.
    파일명: compare_original_watermarked.png
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f'{method} Watermark — Original vs Watermarked  '
        f'(alpha={alpha:.4f} | PSNR={pv:.2f} dB | SSIM={sv:.4f})',
        fontsize=16, fontweight='bold',
    )

    # 원본
    ax = axes[0]
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img, cmap='gray')
    ax.set_title('Original', fontsize=16, fontweight='bold')
    ax.axis('off')

    # 워터마크 삽입본
    ax = axes[1]
    ax.imshow(cv2.cvtColor(wm_img, cv2.COLOR_BGR2RGB) if len(wm_img.shape) == 3 else wm_img, cmap='gray')
    ax.set_title('Watermarked', fontsize=16, fontweight='bold')
    ax.axis('off')

    # Diff × 10
    ax = axes[2]
    diff = np.clip(cv2.absdiff(img, wm_img).astype(float) * 10, 0, 255).astype(np.uint8)
    ax.imshow(cv2.cvtColor(diff, cv2.COLOR_BGR2RGB) if len(diff.shape) == 3 else diff, cmap='gray')
    ax.set_title('Difference × 10', fontsize=16, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, 'compare_original_watermarked.png'),
        dpi=150, bbox_inches='tight',
    )
    plt.close()
