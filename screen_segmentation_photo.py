from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


@dataclass
class ScreenPhotoConfig:
    target_width: int = 1920
    target_height: int = 1080

    brightness_percentile: float = 85.0
    brightness_morph_size: int = 15

    canny_low: int = 30
    canny_high: int = 120
    edge_dilate_size: int = 3

    min_area_frac: float = 0.05
    max_area_frac: float = 0.95
    approx_epsilon_frac: float = 0.02
    max_candidates: int = 20

    w_area: float = 0.20
    w_rectangularity: float = 0.25
    w_convexity: float = 0.15
    w_brightness: float = 0.25
    w_edge_density: float = 0.15

    corner_refine_window: int = 11


@dataclass
class QuadCandidate:
    tl: Point
    tr: Point
    br: Point
    bl: Point
    confidence: float
    method: str
    area: float
    aspect_ratio: float

    @property
    def quad(self) -> Quad:
        return (self.tl, self.tr, self.br, self.bl)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def quad_to_array(quad: Quad) -> np.ndarray:
    return np.asarray(quad, dtype=np.float32)


def polygon_area(points: Sequence[Point]) -> float:
    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_width_height(quad: Quad) -> Tuple[float, float]:
    arr = quad_to_array(quad)
    w_top = float(np.linalg.norm(arr[1] - arr[0]))
    w_bot = float(np.linalg.norm(arr[2] - arr[3]))
    h_left = float(np.linalg.norm(arr[3] - arr[0]))
    h_right = float(np.linalg.norm(arr[2] - arr[1]))
    return (w_top + w_bot) * 0.5, (h_left + h_right) * 0.5


def quad_aspect_ratio(quad: Quad) -> float:
    width, height = quad_width_height(quad)
    if height <= 1e-6:
        return 0.0
    return float(width / height)


def order_quad_corners(pts: np.ndarray) -> Quad:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError("Expected exactly 4 points")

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


def refine_quad_corners(gray: np.ndarray, quad: Quad, window: int = 11) -> Quad:
    corners = np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2)
    win = max(2, int(window // 2))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        refined = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
        return order_quad_corners(refined.reshape(-1, 2))
    except cv2.error:
        return quad


def contour_to_quad_candidates(contour: np.ndarray, cfg: ScreenPhotoConfig) -> list[np.ndarray]:
    cands: list[np.ndarray] = []

    peri = cv2.arcLength(contour, True)
    eps = max(1.0, cfg.approx_epsilon_frac * peri)
    approx = cv2.approxPolyDP(contour, eps, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        cands.append(approx.reshape(4, 2).astype(np.float32))

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.float32)
    cands.append(box)

    return cands


def candidate_score(
    quad_pts: np.ndarray,
    contour: np.ndarray,
    gray: np.ndarray,
    edges: np.ndarray,
    frame_area: float,
    cfg: ScreenPhotoConfig,
) -> Tuple[float, float, float]:
    quad = order_quad_corners(quad_pts)
    arr = quad_to_array(quad).astype(np.int32)
    poly_area = polygon_area(quad)
    if poly_area <= 1.0:
        return -1.0, poly_area, 0.0

    area_frac = poly_area / max(frame_area, 1.0)
    if area_frac < cfg.min_area_frac or area_frac > cfg.max_area_frac:
        return -1.0, poly_area, 0.0

    hull = cv2.convexHull(contour)
    contour_area = max(float(cv2.contourArea(contour)), 1.0)
    hull_area = max(float(cv2.contourArea(hull)), 1.0)

    convexity = clamp01(contour_area / hull_area)
    rectangularity = clamp01(contour_area / max(poly_area, 1.0))
    area_score = clamp01(
        (area_frac - cfg.min_area_frac) / max(cfg.max_area_frac - cfg.min_area_frac, 1e-6)
    )

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, arr, 255)
    brightness = clamp01(float(cv2.mean(gray, mask=mask)[0]) / 255.0)

    mask_edge = np.zeros_like(mask)
    cv2.polylines(mask_edge, [arr], isClosed=True, color=255, thickness=3)
    edge_pixels = cv2.bitwise_and(edges, edges, mask=mask_edge)
    edge_density = float(np.count_nonzero(edge_pixels)) / max(float(np.count_nonzero(mask_edge)), 1.0)
    edge_density = clamp01(edge_density * 4.0)

    score = (
        cfg.w_area * area_score
        + cfg.w_rectangularity * rectangularity
        + cfg.w_convexity * convexity
        + cfg.w_brightness * brightness
        + cfg.w_edge_density * edge_density
    )
    return float(score), float(poly_area), quad_aspect_ratio(quad)


def detect_screen_on_photo(image_bgr: np.ndarray, cfg: ScreenPhotoConfig) -> Optional[QuadCandidate]:
    h, w = image_bgr.shape[:2]
    frame_area = float(h * w)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thr_val = float(np.percentile(blur, cfg.brightness_percentile))
    _, bright = cv2.threshold(blur, thr_val, 255, cv2.THRESH_BINARY)

    k = max(3, int(cfg.brightness_morph_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)

    edges = cv2.Canny(blur, cfg.canny_low, cfg.canny_high)
    kd = max(1, int(cfg.edge_dilate_size))
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kd, kd))
    edges = cv2.dilate(edges, edge_kernel, iterations=1)

    combined = cv2.bitwise_or(bright, edges)
    contours, _ = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    ranked = sorted(contours, key=cv2.contourArea, reverse=True)[: max(1, cfg.max_candidates)]
    best: Optional[QuadCandidate] = None

    for contour in ranked:
        c_area = float(cv2.contourArea(contour))
        if c_area <= 1.0:
            continue

        for cand_pts in contour_to_quad_candidates(contour, cfg):
            try:
                quad = order_quad_corners(cand_pts)
            except Exception:
                continue

            quad = refine_quad_corners(gray, quad, window=cfg.corner_refine_window)
            score, area, aspect = candidate_score(cand_pts, contour, gray, edges, frame_area, cfg)
            if score < 0:
                continue

            qc = QuadCandidate(
                tl=quad[0],
                tr=quad[1],
                br=quad[2],
                bl=quad[3],
                confidence=float(score),
                method="contour+minrect/approx",
                area=float(area),
                aspect_ratio=float(aspect),
            )
            if best is None or qc.confidence > best.confidence:
                best = qc

    return best


def compute_homography(quad: Quad, target_w: int, target_h: int) -> np.ndarray:
    src = quad_to_array(quad).astype(np.float32)
    dst = np.array(
        [
            [0.0, 0.0],
            [float(target_w - 1), 0.0],
            [float(target_w - 1), float(target_h - 1)],
            [0.0, float(target_h - 1)],
        ],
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


def draw_quad(image_bgr: np.ndarray, quad: Quad) -> np.ndarray:
    vis = image_bgr.copy()
    arr = quad_to_array(quad).astype(np.int32)
    cv2.polylines(vis, [arr], isClosed=True, color=(0, 255, 0), thickness=3)
    for i, pt in enumerate(arr):
        cv2.circle(vis, tuple(pt), 6, (0, 0, 255), -1)
        cv2.putText(
            vis,
            str(i),
            (int(pt[0]) + 8, int(pt[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
    return vis


def make_side_by_side(left: np.ndarray, right: np.ndarray, max_height: int = 700) -> np.ndarray:
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]

    scale1 = max_height / h1
    scale2 = max_height / h2

    new_w1 = int(w1 * scale1)
    new_w2 = int(w2 * scale2)

    left_resized = cv2.resize(left, (new_w1, max_height))
    right_resized = cv2.resize(right, (new_w2, max_height))

    return np.hstack([left_resized, right_resized])


def process_photo(
    input_path: Path,
    output_dir: Path,
    cfg: ScreenPhotoConfig,
) -> None:
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"[ERROR] Cannot read image: {input_path}")
        return

    candidate = detect_screen_on_photo(image, cfg)
    if candidate is None:
        print(f"[MISS] Screen quad was not detected: {input_path.name}")
        return

    quad_vis = draw_quad(image, candidate.quad)
    warped = warp_with_quad(image, candidate.quad, cfg.target_width, cfg.target_height)
    compare = make_side_by_side(quad_vis, warped)

    stem = input_path.stem
    detected_path = output_dir / f"{stem}_detected.jpg"
    rectified_path = output_dir / f"{stem}_rectified.jpg"
    compare_path = output_dir / f"{stem}_compare.jpg"

    cv2.imwrite(str(detected_path), quad_vis)
    cv2.imwrite(str(rectified_path), warped)
    cv2.imwrite(str(compare_path), compare)

    print(f"[OK] {input_path.name}")
    print("  confidence:", round(candidate.confidence, 4))
    print("  saved:", detected_path)
    print("  saved:", rectified_path)
    print("  saved:", compare_path)


def process_folder(
    input_folder: str,
    output_dir: str,
    cfg: ScreenPhotoConfig,
) -> None:
    input_dir = Path(input_folder)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        list(input_dir.glob("*.jpg")) +
        list(input_dir.glob("*.jpeg")) +
        list(input_dir.glob("*.png"))
    )

    if not image_files:
        print(f"В папке {input_folder} не найдено изображений")
        return

    print(f"Найдено {len(image_files)} изображений")

    for image_path in image_files:
        process_photo(image_path, output_path, cfg)

    print("Готово")


if __name__ == "__main__":
    cfg = ScreenPhotoConfig(
        target_width=1920,
        target_height=1080,
    )

    process_folder(
        input_folder="full_dataset/test/images",
        output_dir="results_segmentation_photo",
        cfg=cfg,
    )