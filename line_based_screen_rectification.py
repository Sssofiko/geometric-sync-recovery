from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


@dataclass
class HybridRectifyConfig:
    input_folder: str = "full_dataset/test/images"
    output_folder: str = "results_hybrid"

    target_width: int = 1920
    target_height: int = 1080
    preview_height: int = 720

    # preprocessing
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    blur_ksize: int = 5

    # contour branch
    canny_low: int = 40
    canny_high: int = 140
    morph_size: int = 7
    min_area_frac: float = 0.08
    max_area_frac: float = 0.98
    approx_epsilon_frac: float = 0.02
    max_contours: int = 20

    # line branch
    min_line_length_frac: float = 0.10
    horizontal_angle_tol_deg: float = 25.0
    vertical_angle_tol_deg: float = 25.0
    max_line_candidates: int = 80

    # scoring
    w_area: float = 0.20
    w_rectangularity: float = 0.18
    w_edge_support: float = 0.22
    w_line_support: float = 0.15
    w_center_bias: float = 0.08
    w_brightness_inside: float = 0.07
    w_aspect_plausibility: float = 0.10

    # paper mode
    enable_paper_dewarp: bool = True
    paper_text_kernel_w: int = 45
    paper_text_kernel_h: int = 5
    paper_max_vertical_shift_frac: float = 0.08

    # behavior
    save_fail_visualization: bool = True


@dataclass
class QuadCandidate:
    quad: Quad
    method: str
    score: float = 0.0
    area: float = 0.0
    area_frac: float = 0.0
    rectangularity: float = 0.0
    edge_support: float = 0.0
    line_support: float = 0.0
    center_bias: float = 0.0
    brightness_inside: float = 0.0
    aspect_ratio: float = 0.0
    aspect_plausibility: float = 0.0


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def quad_to_array(quad: Quad) -> np.ndarray:
    return np.asarray(quad, dtype=np.float32)


def polygon_area(points: Sequence[Point]) -> float:
    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def order_quad(pts: np.ndarray) -> Quad:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]

    return (
        (float(tl[0]), float(tl[1])),
        (float(tr[0]), float(tr[1])),
        (float(br[0]), float(br[1])),
        (float(bl[0]), float(bl[1])),
    )


def quad_width_height(quad: Quad) -> Tuple[float, float]:
    arr = quad_to_array(quad)
    w1 = float(np.linalg.norm(arr[1] - arr[0]))
    w2 = float(np.linalg.norm(arr[2] - arr[3]))
    h1 = float(np.linalg.norm(arr[3] - arr[0]))
    h2 = float(np.linalg.norm(arr[2] - arr[1]))
    return (w1 + w2) * 0.5, (h1 + h2) * 0.5


def quad_aspect_ratio(quad: Quad) -> float:
    w, h = quad_width_height(quad)
    return float(w / h) if h > 1e-6 else 0.0


def quad_center(quad: Quad) -> np.ndarray:
    return np.mean(quad_to_array(quad), axis=0)


def is_convex_quad(quad: Quad) -> bool:
    pts = quad_to_array(quad).astype(np.float32)
    return bool(cv2.isContourConvex(pts.reshape(-1, 1, 2)))


def refine_quad_corners(gray: np.ndarray, quad: Quad, window: int = 11) -> Quad:
    corners = np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2)
    win = max(2, int(window // 2))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        refined = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
        return order_quad(refined.reshape(-1, 2))
    except cv2.error:
        return quad


def preprocess_for_detection(image_bgr: np.ndarray, cfg: HybridRectifyConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size),
    )
    gray_eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray_eq, (cfg.blur_ksize, cfg.blur_ksize), 0)

    edges = cv2.Canny(blur, cfg.canny_low, cfg.canny_high)

    k = max(3, cfg.morph_size)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return gray_eq, blur, closed


def line_length(line: np.ndarray) -> float:
    x1, y1, x2, y2 = line.astype(float)
    return float(np.hypot(x2 - x1, y2 - y1))


def line_angle_deg(line: np.ndarray) -> float:
    x1, y1, x2, y2 = line.astype(float)
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    return float((angle + 180.0) % 180.0)


def is_horizontal(angle_deg: float, tol: float) -> bool:
    return angle_deg <= tol or angle_deg >= 180.0 - tol


def is_vertical(angle_deg: float, tol: float) -> bool:
    return abs(angle_deg - 90.0) <= tol


def midpoint_xy(line: np.ndarray) -> Tuple[float, float]:
    x1, y1, x2, y2 = line.astype(float)
    return (float((x1 + x2) * 0.5), float((y1 + y2) * 0.5))


def detect_lsd_lines(gray: np.ndarray) -> np.ndarray:
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    res = lsd.detect(gray)
    if res is None or res[0] is None:
        return np.empty((0, 4), dtype=np.float32)
    return res[0].reshape(-1, 4).astype(np.float32)


def cluster_two_groups(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    values = values.astype(np.float32).reshape(-1, 1)
    if len(values) < 2:
        idx = np.arange(len(values))
        return idx, np.array([], dtype=int)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, centers = cv2.kmeans(values, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)
    centers = centers.reshape(-1)

    low_idx = np.where(labels == int(np.argmin(centers)))[0]
    high_idx = np.where(labels == int(np.argmax(centers)))[0]
    return low_idx, high_idx


def fit_infinite_line_from_segments(lines: List[np.ndarray]) -> Optional[np.ndarray]:
    if not lines:
        return None
    pts = []
    for l in lines:
        x1, y1, x2, y2 = l.astype(np.float32)
        pts.extend([[x1, y1], [x2, y2]])
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 2:
        return None

    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    return np.array([vx, vy, x0, y0], dtype=np.float32)


def intersect_lines(line_a: np.ndarray, line_b: np.ndarray) -> Optional[Point]:
    vxa, vya, x1, y1 = line_a.astype(float)
    vxb, vyb, x2, y2 = line_b.astype(float)

    A = np.array([[vxa, -vxb], [vya, -vyb]], dtype=np.float64)
    b = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    det = np.linalg.det(A)
    if abs(det) < 1e-8:
        return None

    t, _ = np.linalg.solve(A, b)
    px = x1 + t * vxa
    py = y1 + t * vya
    return (float(px), float(py))


def generate_line_candidates(gray: np.ndarray, image_shape: Tuple[int, int], cfg: HybridRectifyConfig) -> List[QuadCandidate]:
    img_h, img_w = image_shape
    lines = detect_lsd_lines(gray)
    if len(lines) == 0:
        return []

    min_len = cfg.min_line_length_frac * max(img_w, img_h)
    horizontals: List[np.ndarray] = []
    verticals: List[np.ndarray] = []

    for line in lines:
        if line_length(line) < min_len:
            continue
        angle = line_angle_deg(line)
        if is_horizontal(angle, cfg.horizontal_angle_tol_deg):
            horizontals.append(line)
        elif is_vertical(angle, cfg.vertical_angle_tol_deg):
            verticals.append(line)

    horizontals.sort(key=line_length, reverse=True)
    verticals.sort(key=line_length, reverse=True)
    horizontals = horizontals[: cfg.max_line_candidates]
    verticals = verticals[: cfg.max_line_candidates]

    if len(horizontals) < 2 or len(verticals) < 2:
        return []

    h_positions = np.array([midpoint_xy(l)[1] for l in horizontals], dtype=np.float32)
    v_positions = np.array([midpoint_xy(l)[0] for l in verticals], dtype=np.float32)

    top_idx, bottom_idx = cluster_two_groups(h_positions)
    left_idx, right_idx = cluster_two_groups(v_positions)

    groups = [
        ([horizontals[i] for i in top_idx], [horizontals[i] for i in bottom_idx],
         [verticals[i] for i in left_idx], [verticals[i] for i in right_idx])
    ]

    cands: List[QuadCandidate] = []
    for top_lines, bottom_lines, left_lines, right_lines in groups:
        if not top_lines or not bottom_lines or not left_lines or not right_lines:
            continue

        top_line = fit_infinite_line_from_segments(top_lines)
        bottom_line = fit_infinite_line_from_segments(bottom_lines)
        left_line = fit_infinite_line_from_segments(left_lines)
        right_line = fit_infinite_line_from_segments(right_lines)
        if any(x is None for x in [top_line, bottom_line, left_line, right_line]):
            continue

        tl = intersect_lines(top_line, left_line)
        tr = intersect_lines(top_line, right_line)
        br = intersect_lines(bottom_line, right_line)
        bl = intersect_lines(bottom_line, left_line)
        if any(p is None for p in [tl, tr, br, bl]):
            continue

        quad = order_quad(np.array([tl, tr, br, bl], dtype=np.float32))
        cands.append(QuadCandidate(quad=quad, method="lsd_lines"))
    return cands


def generate_contour_candidates(gray: np.ndarray, closed_edges: np.ndarray, cfg: HybridRectifyConfig) -> List[QuadCandidate]:
    contours, _ = cv2.findContours(closed_edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[: cfg.max_contours]
    cands: List[QuadCandidate] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 1.0:
            continue

        peri = cv2.arcLength(contour, True)
        eps = max(1.0, cfg.approx_epsilon_frac * peri)
        approx = cv2.approxPolyDP(contour, eps, True)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad(approx.reshape(4, 2).astype(np.float32))
            quad = refine_quad_corners(gray, quad, window=11)
            cands.append(QuadCandidate(quad=quad, method="contour_approx"))

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect).astype(np.float32)
        quad = order_quad(box)
        quad = refine_quad_corners(gray, quad, window=11)
        cands.append(QuadCandidate(quad=quad, method="min_area_rect"))

    return cands


def compute_quad_score(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    edges: np.ndarray,
    lsd_lines: np.ndarray,
    cand: QuadCandidate,
    cfg: HybridRectifyConfig,
) -> QuadCandidate:
    img_h, img_w = gray.shape[:2]
    frame_area = float(img_h * img_w)
    quad = cand.quad
    arr = quad_to_array(quad)

    area = polygon_area(quad)
    area_frac = area / max(frame_area, 1.0)

    if area_frac < cfg.min_area_frac or area_frac > cfg.max_area_frac:
        cand.score = -1.0
        return cand

    if not is_convex_quad(quad):
        cand.score = -1.0
        return cand

    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.fillConvexPoly(mask, arr.astype(np.int32), 255)

    contour_area = float(cv2.contourArea(arr.astype(np.float32).reshape(-1, 1, 2)))
    rectangularity = clamp01(contour_area / max(area, 1.0))

    border_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.polylines(border_mask, [arr.astype(np.int32)], True, 255, 4)
    edge_pixels = cv2.bitwise_and(edges, edges, mask=border_mask)
    edge_support = float(np.count_nonzero(edge_pixels)) / max(float(np.count_nonzero(border_mask)), 1.0)
    edge_support = clamp01(edge_support * 4.0)

    line_support = 0.0
    if len(lsd_lines) > 0:
        count_good = 0
        total = 0
        poly = arr.astype(np.float32)

        for line in lsd_lines[:200]:
            x1, y1, x2, y2 = line
            p1 = (float(x1), float(y1))
            p2 = (float(x2), float(y2))
            d1 = cv2.pointPolygonTest(poly, p1, True)
            d2 = cv2.pointPolygonTest(poly, p2, True)

            total += 1
            if abs(d1) < 15 or abs(d2) < 15 or (d1 > 0 and d2 > 0):
                count_good += 1

        line_support = clamp01(count_good / max(total, 1))

    quad_c = quad_center(quad)
    img_c = np.array([img_w / 2.0, img_h / 2.0], dtype=np.float32)
    dist = float(np.linalg.norm(quad_c - img_c))
    max_dist = float(np.linalg.norm(np.array([img_w, img_h], dtype=np.float32)))
    center_bias = 1.0 - clamp01(dist / max(max_dist * 0.5, 1.0))

    brightness_inside = clamp01(float(cv2.mean(gray, mask=mask)[0]) / 255.0)

    aspect = quad_aspect_ratio(quad)
    plausible_ratios = [16 / 9, 4 / 3, 3 / 2, 1.0, 9 / 16, 3 / 4]
    aspect_err = min(abs(np.log((aspect + 1e-6) / r)) for r in plausible_ratios)
    aspect_plausibility = float(np.exp(-aspect_err * 1.5))
    aspect_plausibility = clamp01(aspect_plausibility)

    score = (
        cfg.w_area * clamp01((area_frac - cfg.min_area_frac) / max(cfg.max_area_frac - cfg.min_area_frac, 1e-6))
        + cfg.w_rectangularity * rectangularity
        + cfg.w_edge_support * edge_support
        + cfg.w_line_support * line_support
        + cfg.w_center_bias * center_bias
        + cfg.w_brightness_inside * brightness_inside
        + cfg.w_aspect_plausibility * aspect_plausibility
    )

    cand.score = float(score)
    cand.area = float(area)
    cand.area_frac = float(area_frac)
    cand.rectangularity = float(rectangularity)
    cand.edge_support = float(edge_support)
    cand.line_support = float(line_support)
    cand.center_bias = float(center_bias)
    cand.brightness_inside = float(brightness_inside)
    cand.aspect_ratio = float(aspect)
    cand.aspect_plausibility = float(aspect_plausibility)
    return cand


def deduplicate_candidates(cands: List[QuadCandidate], dist_thr: float = 20.0) -> List[QuadCandidate]:
    unique: List[QuadCandidate] = []
    for cand in cands:
        arr = quad_to_array(cand.quad)
        is_dup = False
        for u in unique:
            arr_u = quad_to_array(u.quad)
            d = float(np.mean(np.linalg.norm(arr - arr_u, axis=1)))
            if d < dist_thr:
                is_dup = True
                break
        if not is_dup:
            unique.append(cand)
    return unique


def compute_homography(quad: Quad, target_w: int, target_h: int) -> np.ndarray:
    src = quad_to_array(quad).astype(np.float32)
    dst = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp_with_quad(image_bgr: np.ndarray, quad: Quad, target_w: int, target_h: int) -> np.ndarray:
    H = compute_homography(quad, target_w, target_h)
    return cv2.warpPerspective(
        image_bgr,
        H,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def detect_paper_like(rectified_bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = detect_lsd_lines(gray)
    if len(lines) == 0:
        return False

    long_lines = [l for l in lines if line_length(l) > 0.25 * max(gray.shape)]
    if not long_lines:
        return False

    h, w = gray.shape[:2]
    ys = []
    for l in long_lines[:100]:
        ang = line_angle_deg(l)
        if is_horizontal(ang, 20):
            ys.append(midpoint_xy(l)[1])

    if len(ys) < 6:
        return False

    return np.std(np.array(ys, dtype=np.float32)) > 0.12 * h


def dewarp_paper_soft(rectified_bgr: np.ndarray, cfg: HybridRectifyConfig) -> np.ndarray:
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    bin_img = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    kw = max(15, cfg.paper_text_kernel_w)
    kh = max(3, cfg.paper_text_kernel_h)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    text_lines = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel)

    h, w = gray.shape[:2]
    band_centers = []
    shifts = []

    n_bands = 24
    band_h = max(8, h // n_bands)

    ref_y = None
    for i in range(n_bands):
        y0 = i * band_h
        y1 = min(h, y0 + band_h)
        band = text_lines[y0:y1, :]

        ys, xs = np.where(band > 0)
        if len(ys) < 50:
            continue

        center_y = y0 + float(np.median(ys))
        band_centers.append(center_y)

        if ref_y is None:
            ref_y = center_y
        shifts.append(center_y - ref_y)

    if len(band_centers) < 6:
        return rectified_bgr

    band_centers = np.array(band_centers, dtype=np.float32)
    shifts = np.array(shifts, dtype=np.float32)

    shift_interp = np.interp(np.arange(h, dtype=np.float32), band_centers, shifts, left=shifts[0], right=shifts[-1])
    max_shift = cfg.paper_max_vertical_shift_frac * h
    shift_interp = np.clip(shift_interp, -max_shift, max_shift)

    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_y = map_y - shift_interp[:, None].astype(np.float32)

    dewarped = cv2.remap(
        rectified_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return dewarped


def draw_candidate_overlay(
    image_bgr: np.ndarray,
    best: QuadCandidate,
    all_candidates: List[QuadCandidate],
) -> np.ndarray:
    vis = image_bgr.copy()

    for cand in all_candidates:
        pts = quad_to_array(cand.quad).astype(np.int32)
        color = (255, 180, 0) if cand.method == "lsd_lines" else (0, 180, 255)
        cv2.polylines(vis, [pts], True, color, 2)

    pts = quad_to_array(best.quad).astype(np.int32)
    cv2.polylines(vis, [pts], True, (0, 255, 0), 4)

    for i, (x, y) in enumerate(best.quad):
        cv2.circle(vis, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(
            vis, str(i), (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

    lines = [
        f"best={best.method} score={best.score:.3f}",
        f"area={best.area_frac:.3f} rect={best.rectangularity:.3f} edge={best.edge_support:.3f}",
        f"line={best.line_support:.3f} aspect={best.aspect_ratio:.3f}",
    ]
    y = 30
    for text in lines:
        cv2.putText(vis, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y += 30

    return vis


def make_side_by_side(left: np.ndarray, right: np.ndarray, height: int) -> np.ndarray:
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]

    s1 = height / h1
    s2 = height / h2

    left_r = cv2.resize(left, (int(w1 * s1), height))
    right_r = cv2.resize(right, (int(w2 * s2), height))

    return np.hstack([left_r, right_r])


def detect_best_quad(image_bgr: np.ndarray, cfg: HybridRectifyConfig) -> Tuple[Optional[QuadCandidate], List[QuadCandidate], np.ndarray]:
    gray, blur, edges = preprocess_for_detection(image_bgr, cfg)
    lsd_lines = detect_lsd_lines(blur)

    candidates: List[QuadCandidate] = []
    candidates.extend(generate_line_candidates(blur, gray.shape[:2], cfg))
    candidates.extend(generate_contour_candidates(blur, edges, cfg))

    candidates = deduplicate_candidates(candidates)
    if not candidates:
        return None, [], lsd_lines

    scored: List[QuadCandidate] = []
    for cand in candidates:
        scored.append(compute_quad_score(image_bgr, gray, edges, lsd_lines, cand, cfg))

    scored = [c for c in scored if c.score >= 0]
    if not scored:
        return None, [], lsd_lines

    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[0], scored, lsd_lines


def save_fail_visualization(image_bgr: np.ndarray, out_path: Path, lsd_lines: np.ndarray) -> None:
    vis = image_bgr.copy()
    for line in lsd_lines[:200]:
        x1, y1, x2, y2 = map(int, line)
        cv2.line(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
    cv2.imwrite(str(out_path), vis)


def process_image(image_path: Path, out_dir: Path, cfg: HybridRectifyConfig) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] cannot read {image_path}")
        return

    best, all_candidates, lsd_lines = detect_best_quad(image, cfg)
    stem = image_path.stem

    if best is None:
        print(f"[MISS] quad not found: {image_path.name}")
        if cfg.save_fail_visualization:
            save_fail_visualization(image, out_dir / f"{stem}_fail.jpg", lsd_lines)
        return

    detected = draw_candidate_overlay(image, best, all_candidates)
    rectified = warp_with_quad(image, best.quad, cfg.target_width, cfg.target_height)

    used_paper_dewarp = False
    if cfg.enable_paper_dewarp and detect_paper_like(rectified):
        rectified2 = dewarp_paper_soft(rectified, cfg)
        if rectified2 is not None:
            rectified = rectified2
            used_paper_dewarp = True

    compare = make_side_by_side(detected, rectified, cfg.preview_height)

    detected_path = out_dir / f"{stem}_detected.jpg"
    rectified_path = out_dir / f"{stem}_rectified.jpg"
    compare_path = out_dir / f"{stem}_compare.jpg"

    cv2.imwrite(str(detected_path), detected)
    cv2.imwrite(str(rectified_path), rectified)
    cv2.imwrite(str(compare_path), compare)

    print(f"[OK] {image_path.name}")
    print(f"  method: {best.method}")
    print(f"  score: {best.score:.4f}")
    print(f"  paper_dewarp: {used_paper_dewarp}")
    print(f"  saved: {detected_path}")
    print(f"  saved: {rectified_path}")
    print(f"  saved: {compare_path}")


def process_folder(cfg: HybridRectifyConfig) -> None:
    in_dir = Path(cfg.input_folder)
    out_dir = Path(cfg.output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        list(in_dir.glob("*.jpg")) +
        list(in_dir.glob("*.jpeg")) +
        list(in_dir.glob("*.png"))
    )

    if not files:
        print(f"No images found in {in_dir}")
        return

    print(f"Found {len(files)} images")
    for path in files:
        process_image(path, out_dir, cfg)

    print("Done")


if __name__ == "__main__":
    cfg = HybridRectifyConfig(
        input_folder="full_dataset/test/images",
        output_folder="results_hybrid",
        target_width=1920,
        target_height=1080,
        preview_height=720,
        enable_paper_dewarp=True,
    )
    process_folder(cfg)