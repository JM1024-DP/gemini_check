#!/usr/bin/env python3
"""
AKAZE Template Matching for Geometric Attack Robustness
========================================================
v2 개선 사항 (기존 대비):
  - [전략 A] 다각도 사전 정렬: 8방향 후보 회전 중 inlier 최대 각도 선택
  - [전략 B] 적응형 RANSAC 캐스케이드: 4단계 임계값 완화 재시도
  - [전략 C] Affine 폴백: Homography 실패 시 6자유도 Affine 변환으로 대체
  - [폴백]   전부 실패해도 사전 정렬 이미지 반환 (기존: 손상 이미지 그대로)

외부 공개 API (기존과 동일 — 하위 호환):
  create_akaze_template / save_template / load_template
  correct_geometry / extract_with_geometric_correction
"""

import numpy as np
import cv2
import json

# ============================================================
# 1. Template Creation  (변경 없음)
# ============================================================

def create_akaze_template(img, max_keypoints=2000):
    """Extract AKAZE keypoints/descriptors from original image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    akaze = cv2.AKAZE_create(
        descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
        descriptor_size=0, descriptor_channels=3,
        threshold=0.001, nOctaves=4, nOctaveLayers=4)
    kps, des = akaze.detectAndCompute(gray, None)
    if len(kps) == 0:
        print("WARNING: No AKAZE keypoints found!")
        return None
    idx  = np.argsort([-k.response for k in kps])[:max_keypoints]
    kps  = [kps[i] for i in idx]
    des  = des[idx]
    kp_data = [{'pt': list(k.pt), 'size': float(k.size), 'angle': float(k.angle),
                'response': float(k.response), 'octave': int(k.octave),
                'class_id': int(k.class_id)} for k in kps]
    template = {'keypoints': kp_data, 'descriptors': des.tolist(),
                'image_shape': list(img.shape[:2]), 'n_keypoints': len(kps)}
    print(f"AKAZE Template: {len(kps)} keypoints extracted")
    return template


def save_template(template, path):
    with open(path, 'w') as f:
        json.dump(template, f)


def load_template(path):
    with open(path) as f:
        return json.load(f)


def _deserialize_kps(template):
    kps = [cv2.KeyPoint(x=float(k['pt'][0]), y=float(k['pt'][1]),
           size=float(k['size']), angle=float(k['angle']),
           response=float(k['response']), octave=int(k['octave']),
           class_id=int(k['class_id'])) for k in template['keypoints']]
    des = np.array(template['descriptors'], dtype=np.uint8)
    return kps, des


# ============================================================
# 2. Core Matching — single orientation, 파라미터 노출
# ============================================================

def _match_and_homography(img_query, kp_orig, des_orig, orig_h, orig_w,
                          ransac_thresh=5.0, min_matches=10, ratio_thresh=0.75):
    """
    단일 방향 AKAZE 매칭 + RANSAC Homography.

    Parameters
    ----------
    ratio_thresh : Lowe ratio test 임계값 (낮을수록 엄격)

    Returns
    -------
    (H, n_inliers, corrected_img, info_dict)
    """
    gray = (cv2.cvtColor(img_query, cv2.COLOR_BGR2GRAY)
            if len(img_query.shape) == 3 else img_query.copy())

    akaze = cv2.AKAZE_create(
        descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
        descriptor_size=0, descriptor_channels=3,
        threshold=0.001, nOctaves=4, nOctaveLayers=4)
    kp_q, des_q = akaze.detectAndCompute(gray, None)

    if des_q is None or len(kp_q) < min_matches:
        return None, 0, img_query, {
            'status': 'insufficient_kp',
            'n_kp': len(kp_q) if kp_q else 0
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        matches = bf.knnMatch(des_orig, des_q, k=2)
    except cv2.error:
        return None, 0, img_query, {'status': 'match_error'}

    good = [m for m, n in matches
            if len([m, n]) == 2 and m.distance < ratio_thresh * n.distance] if matches else []

    if len(good) < min_matches:
        return None, 0, img_query, {
            'status': 'insufficient_matches', 'n_good': len(good)
        }

    pts_o = np.float32([kp_orig[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_q = np.float32([kp_q[m.trainIdx].pt    for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_q, pts_o, cv2.RANSAC, ransac_thresh)
    if H is None:
        return None, 0, img_query, {'status': 'homography_failed'}

    n_inliers = int(mask.sum()) if mask is not None else 0
    corrected = cv2.warpPerspective(
        img_query, H, (orig_w, orig_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    info = {
        'status': 'success',
        'n_good': len(good),
        'n_inliers': n_inliers,
        'inlier_ratio': n_inliers / len(good) if good else 0,
    }
    return H, n_inliers, corrected, info


# ============================================================
# 3. [전략 A] 다각도 사전 정렬
# ============================================================

# 시도할 후보 각도 (°) — 45° 간격 8방향
_PREALIGN_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def _try_angle_prealign(attacked_img, kp_orig, des_orig, orig_h, orig_w):
    """
    후보 각도별로 coarse 회전 → AKAZE inlier 수 비교 → 최적 각도의 이미지 반환.

    회전 기준: 이미지 중심, BORDER_REFLECT 패딩.
    매칭은 빠른 확인용이므로 ransac_thresh·min_matches를 완화해서 사용.

    Returns
    -------
    (best_img, best_angle)
    """
    h, w       = attacked_img.shape[:2]
    best_n     = -1
    best_img   = attacked_img
    best_angle = 0

    for angle in _PREALIGN_ANGLES:
        if angle == 0:
            candidate = attacked_img
        else:
            M         = cv2.getRotationMatrix2D((w / 2, h / 2), -float(angle), 1.0)
            candidate = cv2.warpAffine(attacked_img, M, (w, h),
                                       borderMode=cv2.BORDER_REFLECT)

        # coarse 단계: 임계값 완화
        _, n_in, _, _ = _match_and_homography(
            candidate, kp_orig, des_orig, orig_h, orig_w,
            ransac_thresh=8.0,
            min_matches=4,
            ratio_thresh=0.85,
        )
        if n_in > best_n:
            best_n, best_img, best_angle = n_in, candidate, angle

    print(f"  [PreAlign] best_angle={best_angle}°, inliers={best_n}")
    return best_img, best_angle


# ============================================================
# 4. [전략 B] 적응형 RANSAC 캐스케이드
# ============================================================

# (ransac_thresh, min_matches, ratio_thresh) — 단계별 완화
_ADAPTIVE_STAGES = [
    (4.0,  10, 0.75),   # Stage 1: 엄격
    (6.0,   8, 0.80),   # Stage 2: 중간
    (10.0,  6, 0.85),   # Stage 3: 완화
    (15.0,  4, 0.90),   # Stage 4: 최후 수단
]


def _match_homography_adaptive(img_query, kp_orig, des_orig, orig_h, orig_w):
    """
    RANSAC 임계값·최소 매칭 수·ratio를 단계적으로 완화하며 재시도.
    첫 성공 단계의 결과를 즉시 반환.
    """
    for stage_idx, (rt, mm, ratio) in enumerate(_ADAPTIVE_STAGES):
        H, n_in, corrected, info = _match_and_homography(
            img_query, kp_orig, des_orig, orig_h, orig_w,
            ransac_thresh=rt, min_matches=mm, ratio_thresh=ratio)

        if H is not None and n_in >= mm:
            info['adaptive_stage']  = stage_idx
            info['adaptive_params'] = {'ransac': rt, 'min_m': mm, 'ratio': ratio}
            print(f"  [AdaptiveH] Stage {stage_idx + 1} 성공: "
                  f"inliers={n_in}, thresh={rt}, ratio={ratio}")
            return H, n_in, corrected, info

        print(f"  [AdaptiveH] Stage {stage_idx + 1} 실패 "
              f"(inliers={n_in}, thresh={rt}) → 완화")

    return None, 0, img_query, {'status': 'adaptive_all_failed'}


# ============================================================
# 5. [전략 C] Affine 폴백
# ============================================================

def _try_affine_fallback(img_query, kp_orig, des_orig, orig_h, orig_w,
                         min_matches=4, ransac_thresh=8.0, ratio_thresh=0.85):
    """
    Homography(8자유도) 실패 시 Affine 변환(6자유도)으로 폴백.
    순수 회전·스케일 공격에는 Affine이 더 안정적.

    Returns
    -------
    (A_or_None, corrected_img, info_dict)
    """
    gray = (cv2.cvtColor(img_query, cv2.COLOR_BGR2GRAY)
            if len(img_query.shape) == 3 else img_query.copy())

    akaze = cv2.AKAZE_create(
        descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
        descriptor_size=0, descriptor_channels=3,
        threshold=0.001, nOctaves=4, nOctaveLayers=4)
    kp_q, des_q = akaze.detectAndCompute(gray, None)

    if des_q is None or len(kp_q) < min_matches:
        return None, img_query, {'status': 'affine_insufficient_kp'}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        matches = bf.knnMatch(des_orig, des_q, k=2)
    except cv2.error:
        return None, img_query, {'status': 'affine_match_error'}

    good = [m for m, n in matches
            if len([m, n]) == 2 and m.distance < ratio_thresh * n.distance] if matches else []

    if len(good) < min_matches:
        return None, img_query, {
            'status': 'affine_insufficient_matches', 'n_good': len(good)
        }

    pts_o = np.float32([kp_orig[m.queryIdx].pt for m in good])
    pts_q = np.float32([kp_q[m.trainIdx].pt    for m in good])

    A, mask = cv2.estimateAffine2D(
        pts_q, pts_o,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh)

    if A is None:
        return None, img_query, {'status': 'affine_estimation_failed'}

    n_inliers = int(mask.sum()) if mask is not None else 0
    corrected = cv2.warpAffine(
        img_query, A, (orig_w, orig_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    info = {
        'status':      'affine_success',
        'n_good':      len(good),
        'n_inliers':   n_inliers,
        'inlier_ratio': n_inliers / len(good) if good else 0,
    }
    print(f"  [AffineFallback] 성공: inliers={n_inliers}")
    return A, corrected, info


# ============================================================
# 6. 통합 파이프라인  correct_geometry()  (공개 API — 하위 호환)
# ============================================================

def correct_geometry(attacked_img, template, min_matches=8, ransac_thresh=5.0):
    """
    개선된 3단계 기하 보정 파이프라인.

    Step 1. [전략 A] 다각도 사전 정렬 (8방향 후보 각도)
    Step 2. [전략 B] 적응형 RANSAC Homography (4단계 임계값 완화)
    Step 3. [전략 C] Affine 폴백 (Homography 실패 시)
    Step 4.          전부 실패 → 사전 정렬만 적용된 이미지 반환
                     (기존: 손상 이미지 그대로 반환보다 나음)

    Parameters
    ----------
    attacked_img   : 공격된 이미지 (BGR or gray)
    template       : create_akaze_template() 반환값
    min_matches    : 하위 호환 유지용 (내부적으로 _ADAPTIVE_STAGES 사용)
    ransac_thresh  : 하위 호환 유지용 (내부적으로 _ADAPTIVE_STAGES 사용)

    Returns
    -------
    (corrected_img, transform_or_None, info_dict)
    """
    orig_h, orig_w = template['image_shape']
    kp_orig, des_orig = _deserialize_kps(template)

    # ── Step 1: 다각도 사전 정렬 ─────────────────────────────────────────────
    prealigned, best_angle = _try_angle_prealign(
        attacked_img, kp_orig, des_orig, orig_h, orig_w)

    # ── Step 2: 적응형 Homography ────────────────────────────────────────────
    H, n_in_h, corrected_h, info_h = _match_homography_adaptive(
        prealigned, kp_orig, des_orig, orig_h, orig_w)
    info_h['pre_align_angle']    = best_angle
    info_h['transpose_detected'] = False      # 하위 호환 키 유지

    if H is not None and n_in_h >= 4:
        info_h['method'] = 'homography'
        print(f"  ✅ [AKAZE] Homography 성공: "
              f"inliers={n_in_h}, pre_angle={best_angle}°")
        return corrected_h, H, info_h

    # ── Step 3: Affine 폴백 ──────────────────────────────────────────────────
    print(f"  ⚠️  [AKAZE] Homography 최종 실패 → Affine 폴백")
    A, corrected_a, info_a = _try_affine_fallback(
        prealigned, kp_orig, des_orig, orig_h, orig_w)
    info_a['pre_align_angle']    = best_angle
    info_a['transpose_detected'] = False      # 하위 호환 키 유지

    if A is not None:
        info_a['method'] = 'affine_fallback'
        return corrected_a, A, info_a

    # ── Step 4: 전부 실패 ────────────────────────────────────────────────────
    print(f"  ❌ [AKAZE] 모든 보정 실패 → 사전 정렬 이미지 사용 (angle={best_angle}°)")
    fallback_info = {
        'status':             'all_failed_prealign_only',
        'method':             'prealign_only',
        'pre_align_angle':    best_angle,
        'transpose_detected': False,
    }
    return prealigned, None, fallback_info


# ============================================================
# 7. Integration Helper  (공개 API — 변경 없음)
# ============================================================

def extract_with_geometric_correction(attacked_img, template, orig_img,
                                       embedded_regions, n_bits, alpha,
                                       extract_fn_nb, extract_fn_blind):
    """
    correct_geometry() 로 기하 보정 후 워터마크 추출.

    correct_geometry 가 v2 파이프라인을 사용하므로
    이 함수의 시그니처·반환값은 기존과 동일.
    """
    corrected, transform, match_info = correct_geometry(attacked_img, template)

    # transform이 None(전부 실패)이어도 prealigned 이미지를 활용
    target = corrected

    orig_h, orig_w = template['image_shape']
    if target.shape[0] != orig_h or target.shape[1] != orig_w:
        target = cv2.resize(target, (orig_w, orig_h))

    result = {
        'match_info': match_info,
        'corrected':  transform is not None,
        'target_img': target,   # 기하 보정된 이미지 — extract_votes 재사용을 위해 보존
    }

    if orig_img is not None:
        bits_nb, nr_nb = extract_fn_nb(
            target, orig_img, embedded_regions, n_bits, alpha)
        result['bits_nonblind']      = bits_nb
        result['n_regions_nonblind'] = nr_nb

    bits_b, nr_b = extract_fn_blind(
        target, None, embedded_regions, n_bits, alpha)
    result['bits_blind']      = bits_b
    result['n_regions_blind'] = nr_b

    return result
