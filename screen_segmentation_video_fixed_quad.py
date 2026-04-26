"""
VWM-2293 Screen Segmentation — Fixed Quad Tool (v5)
====================================================
Purpose:
    Detect screen boundaries in phone-recorded video (tripod/static scenario),
    estimate a robust fixed quad, and optionally export QC rectified video.

Key design decisions:
    - Fixed quad is estimated ONLY from the beginning of the video (probe window).
    - Static mode uses ONE homography for all frames — no per-frame re-detection.
    - QC video export uses ffv1 or libx264+yuv444p — NEVER libx264rgb/gbrp.
    - Decode path does NOT go through this file's video export.
      Decode path uses fixed_quad.json + in-memory rectification.
    - Logs are truthful: "quad applied to N frames" is not "N frames detected".

Public API for external consumers (v5_stream_decode.py, v5_diagnostics.py):
    estimate_fixed_quad(video_path, cfg) -> FixedQuadResult
    compute_homography(quad, target_w, target_h) -> np.ndarray
    load_fixed_quad_json(path) -> FixedQuadResult
    warp_frame_with_homography(frame, H, target_w, target_h) -> np.ndarray

Version: 5.0.0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

VERSION = "5.1.0"

Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


# ============================================================
# Logging
# ============================================================

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[{_ts()}] {msg}", flush=True)


# ============================================================
# Dataclasses
# ============================================================

@dataclass
class ScreenSegmentationConfig:
    """Full configuration for screen detection, static probe, and QC export."""

    mode: str = "auto"  # auto | static | dynamic

    target_width: int = 1920
    target_height: int = 1080

    # --- Brightness detection ---
    brightness_percentile: float = 85.0
    brightness_morph_size: int = 15

    # --- Edge detection ---
    canny_low: int = 30
    canny_high: int = 120
    edge_dilate_size: int = 3

    # --- Contour filtering ---
    min_area_frac: float = 0.05
    max_area_frac: float = 0.95
    approx_epsilon_frac: float = 0.02
    max_candidates: int = 20

    # --- Scoring weights ---
    w_area: float = 0.20
    w_rectangularity: float = 0.25
    w_convexity: float = 0.15
    w_brightness: float = 0.25
    w_edge_density: float = 0.15

    # --- Sub-pixel refinement ---
    corner_refine_window: int = 11

    # --- Static probe ---
    static_probe_seconds: float = 12.0
    static_probe_count: int = 15
    static_min_detections: int = 8
    static_max_corner_std_px: float = 8.0
    static_max_center_std_px: float = 4.0
    static_max_area_rel_std: float = 0.015
    static_max_aspect_ratio_std: float = 0.04
    static_outlier_mad_factor: float = 2.5

    # --- Dynamic mode ---
    temporal_smooth_alpha: float = 0.7
    max_frame_jump_px: float = 80.0
    dynamic_detect_every_n_frames: int = 1
    reuse_last_quad_on_miss: bool = True
    dynamic_conservative_blend: float = 0.15

    # --- Preview / contact sheet ---
    save_probe_contact_sheet: bool = True
    save_preview_frames: bool = False
    preview_every_n_frames: int = 300

    # --- QC video export (NOT decode path) ---
    export_qc_video: bool = False
    qc_codec: str = "ffv1"  # ffv1 | h264_yuv444p
    qc_video_name: str = ""
    ffmpeg_bin: str = "ffmpeg"
    ffmpeg_preset: str = "ultrafast"
    ffmpeg_crf: int = 0

    # --- Auto content start detection ---
    auto_find_content_start: bool = False
    content_start_scan_max_sec: float = 60.0
    content_start_cr_threshold: float = 100.0
    content_start_min_run_sec: float = 1.0

    # --- FPS drift correction ---
    source_fps: Optional[float] = None
    compute_fps_drift: bool = True

    # --- Source video comparison ---
    compare_with_source: bool = False
    source_video_path: Optional[str] = None
    session_manifest_path: Optional[str] = None
    comparison_n_frames: int = 10
    comparison_start_sec: float = 5.0

    # --- Limits ---
    max_frames: Optional[int] = None
    verbose: bool = True

    def validate(self) -> None:
        if self.mode not in {"auto", "static", "dynamic"}:
            raise ValueError(f"Unsupported mode={self.mode!r}")
        if self.target_width <= 0 or self.target_height <= 0:
            raise ValueError("target_width and target_height must be positive")
        if self.static_probe_seconds <= 0:
            raise ValueError("static_probe_seconds must be positive")
        if self.static_probe_count <= 0:
            raise ValueError("static_probe_count must be positive")
        if self.static_min_detections <= 0:
            raise ValueError("static_min_detections must be positive")
        if self.qc_codec not in {"ffv1", "h264_yuv444p"}:
            raise ValueError("qc_codec must be 'ffv1' or 'h264_yuv444p'")
        if self.dynamic_detect_every_n_frames <= 0:
            raise ValueError("dynamic_detect_every_n_frames must be positive")
        if self.corner_refine_window <= 1:
            raise ValueError("corner_refine_window must be > 1")


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    pix_fmt: str
    codec_name: str
    duration: float
    frame_count: int


@dataclass
class QuadCandidate:
    frame_idx: int
    time_sec: float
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


@dataclass
class QuadDispersionMetrics:
    corner_std_max_px: float
    corner_std_mean_px: float
    center_std_px: float
    area_rel_std: float
    aspect_ratio_std: float
    num_samples: int
    num_valid: int


@dataclass
class StaticSceneDecision:
    is_static_scene: bool
    reason: str
    metrics: QuadDispersionMetrics
    thresholds_used: Dict[str, float]


@dataclass
class FixedQuadResult:
    fixed_quad: Quad
    aggregation_method: str
    probe_candidates: List[QuadCandidate]
    dispersion_metrics: QuadDispersionMetrics
    static_decision: StaticSceneDecision
    probe_detection_rate: float
    content_start_sec: float = 0.0
    temporal_stability: float = 0.0
    temporal_stability_pass: bool = False
    temporal_stability_measured_at_sec: float = 0.0


@dataclass
class QCOutputs:
    qc_video_path: Optional[str] = None
    preview_dir: Optional[str] = None
    probe_contact_sheet_path: Optional[str] = None


@dataclass
class ScreenSegmentationRunResult:
    input_video: str
    output_dir: str
    mode_requested: str
    mode_used: str
    video_meta: VideoMeta
    frames_processed: int
    frames_detected: int
    detection_rate: float
    frames_warped_qc: int
    fixed_quad_result: Optional[FixedQuadResult] = None
    dynamic_quads_saved: Optional[str] = None
    qc_outputs: QCOutputs = field(default_factory=QCOutputs)
    warnings: List[str] = field(default_factory=list)


# ============================================================
# JSON-safe serialization
# ============================================================

def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses / numpy types to JSON-safe Python objects."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return str(obj)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ============================================================
# Geometry primitives
# ============================================================

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def quad_to_array(quad: Quad) -> np.ndarray:
    """Convert Quad (4 points) to float32 array shape (4, 2)."""
    return np.asarray(quad, dtype=np.float32)


def polygon_area(points: Sequence[Point]) -> float:
    """Shoelace formula for polygon area."""
    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_center(quad: Quad) -> np.ndarray:
    return np.mean(quad_to_array(quad), axis=0)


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
    """Order 4 points as TL, TR, BR, BL (clockwise from top-left)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError("order_quad_corners expects exactly 4 points")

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
    """Sub-pixel corner refinement via cv2.cornerSubPix."""
    if gray.ndim != 2:
        raise ValueError("refine_quad_corners expects grayscale image")
    corners = np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2)
    win = max(2, int(window // 2))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        refined = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
        return order_quad_corners(refined.reshape(-1, 2))
    except cv2.error:
        return quad


def quad_jump_px(q1: Quad, q2: Quad) -> float:
    """Maximum corner displacement between two quads."""
    a = quad_to_array(q1)
    b = quad_to_array(q2)
    return float(np.max(np.linalg.norm(a - b, axis=1)))


def smooth_quad(prev_quad: Quad, new_quad: Quad, alpha: float) -> Quad:
    """EMA blend: result = alpha * prev + (1-alpha) * new."""
    a = quad_to_array(prev_quad)
    b = quad_to_array(new_quad)
    out = alpha * a + (1.0 - alpha) * b
    return order_quad_corners(out)


# ============================================================
# Homography (public API for v5_stream_decode)
# ============================================================

def compute_homography(quad: Quad, target_w: int, target_h: int) -> np.ndarray:
    """Compute perspective transform matrix from quad to target rectangle.

    Returns 3x3 float64 homography matrix.
    This is the primary API for stream decode: compute once, apply to every frame.
    """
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
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        H = cv2.getPerspectiveTransform(src, dst)
    return H


def warp_frame_with_homography(
    frame_bgr: np.ndarray,
    H: np.ndarray,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Apply pre-computed homography to a frame."""
    return cv2.warpPerspective(
        frame_bgr, H, (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def warp_frame_with_quad(
    frame_bgr: np.ndarray,
    quad: Quad,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Convenience: compute homography from quad and warp in one call."""
    H = compute_homography(quad, target_w, target_h)
    return warp_frame_with_homography(frame_bgr, H, target_w, target_h)


# ============================================================
# Video utilities
# ============================================================

def ffprobe_json(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8")
    return json.loads(out)


def probe_video(video_path: Path) -> VideoMeta:
    info = ffprobe_json(video_path)
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError(f"No video stream found in {video_path}")

    fr = v.get("avg_frame_rate", "0/0")
    try:
        a, b = fr.split("/")
        fps = float(a) / float(b) if float(b) != 0 else 30.0
    except Exception:
        fps = 30.0

    duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    frame_count_raw = v.get("nb_frames", None)
    if frame_count_raw is not None and str(frame_count_raw).isdigit():
        frame_count = int(frame_count_raw)
    else:
        frame_count = int(round(duration * fps)) if duration > 0 and fps > 0 else 0

    return VideoMeta(
        width=int(v["width"]),
        height=int(v["height"]),
        fps=float(fps),
        pix_fmt=str(v.get("pix_fmt", "unknown")),
        codec_name=str(v.get("codec_name", "unknown")),
        duration=float(duration),
        frame_count=int(frame_count),
    )


def sample_probe_timestamps(
    duration: float, probe_seconds: float, probe_count: int, offset: float = 0.0,
) -> List[float]:
    """Return evenly spaced timestamps in a probe window, optionally offset from t=0."""
    available = max(0.0, float(duration) - offset)
    dur = max(0.0, min(available, float(probe_seconds)))
    if probe_count <= 1:
        return [offset]
    if dur <= 1e-6:
        return [offset for _ in range(probe_count)]
    return [offset + float(x) for x in np.linspace(0.0, dur, num=probe_count, endpoint=False)]


def read_frame_at_time(
    video_path: Path, t_sec: float
) -> Tuple[bool, Optional[np.ndarray], int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, None, -1
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t_sec) * 1000.0)
    ok, frame = cap.read()
    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1 if ok else -1
    cap.release()
    return ok, frame, frame_idx


# ============================================================
# Detection internals
# ============================================================

def contour_to_quad_candidates(
    contour: np.ndarray, cfg: ScreenSegmentationConfig
) -> List[np.ndarray]:
    """Extract potential 4-point quads from a contour."""
    cands: List[np.ndarray] = []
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
    cfg: ScreenSegmentationConfig,
) -> Tuple[float, float, float]:
    """Score a quad candidate. Returns (score, area, aspect_ratio). score < 0 = reject."""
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
        (area_frac - cfg.min_area_frac)
        / max(cfg.max_area_frac - cfg.min_area_frac, 1e-6)
    )

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, arr, 255)
    brightness = float(cv2.mean(gray, mask=mask)[0]) / 255.0
    brightness = clamp01(brightness)

    mask_edge = np.zeros_like(mask)
    cv2.polylines(mask_edge, [arr], isClosed=True, color=255, thickness=3)
    edge_pixels = cv2.bitwise_and(edges, edges, mask=mask_edge)
    edge_density = float(np.count_nonzero(edge_pixels)) / max(
        float(np.count_nonzero(mask_edge)), 1.0
    )
    edge_density = clamp01(edge_density * 4.0)

    score = (
        cfg.w_area * area_score
        + cfg.w_rectangularity * rectangularity
        + cfg.w_convexity * convexity
        + cfg.w_brightness * brightness
        + cfg.w_edge_density * edge_density
    )
    return float(score), float(poly_area), quad_aspect_ratio(quad)


def detect_screen_on_frame(
    frame_bgr: np.ndarray,
    cfg: ScreenSegmentationConfig,
    frame_idx: int = -1,
    time_sec: float = -1.0,
) -> Optional[QuadCandidate]:
    """Run multi-strategy screen detection on a single frame.

    Returns the best QuadCandidate or None if nothing found.
    """
    h, w = frame_bgr.shape[:2]
    frame_area = float(h * w)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Brightness mask
    thr_val = float(np.percentile(blur, cfg.brightness_percentile))
    _, bright = cv2.threshold(blur, thr_val, 255, cv2.THRESH_BINARY)
    k = max(3, int(cfg.brightness_morph_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)

    # Edge mask
    edges = cv2.Canny(blur, cfg.canny_low, cfg.canny_high)
    kd = max(1, int(cfg.edge_dilate_size))
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kd, kd))
    edges = cv2.dilate(edges, edge_kernel, iterations=1)

    # Combined contour search
    combined = cv2.bitwise_or(bright, edges)
    contours, _ = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    ranked = sorted(contours, key=cv2.contourArea, reverse=True)[
        : max(1, cfg.max_candidates)
    ]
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
            score, area, aspect = candidate_score(
                cand_pts, contour, gray, edges, frame_area, cfg
            )
            if score < 0:
                continue
            qc = QuadCandidate(
                frame_idx=int(frame_idx),
                time_sec=float(time_sec),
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


# ============================================================
# Static probe / aggregation / dispersion
# ============================================================

def annotate_probe_frame(
    frame_bgr: np.ndarray, candidate: Optional[QuadCandidate], title: str
) -> np.ndarray:
    """Draw detected quad and confidence on a frame copy for visual QC."""
    vis = frame_bgr.copy()
    if candidate is not None:
        arr = quad_to_array(candidate.quad).astype(np.int32)
        cv2.polylines(vis, [arr], isClosed=True, color=(0, 255, 0), thickness=3)
        for idx, pt in enumerate(arr):
            cv2.circle(vis, tuple(pt), 6, (0, 0, 255), -1)
            cv2.putText(
                vis, str(idx), tuple(pt + np.array([8, -8])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )
        text = f"conf={candidate.confidence:.3f}"
        cv2.putText(vis, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    else:
        cv2.putText(
            vis, "NO DETECTION", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
        )
    cv2.putText(
        vis, title, (20, vis.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )
    return vis


def build_contact_sheet(
    images_bgr: Sequence[np.ndarray], cols: int = 3, pad: int = 8
) -> np.ndarray:
    """Tile multiple images into a single contact sheet."""
    if not images_bgr:
        raise ValueError("No images for contact sheet")
    cols = max(1, int(cols))
    rows = int(math.ceil(len(images_bgr) / cols))
    max_h = max(img.shape[0] for img in images_bgr)
    max_w = max(img.shape[1] for img in images_bgr)

    sheet_h = rows * max_h + (rows + 1) * pad
    sheet_w = cols * max_w + (cols + 1) * pad
    sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)

    for idx, img in enumerate(images_bgr):
        r = idx // cols
        c = idx % cols
        y0 = pad + r * (max_h + pad)
        x0 = pad + c * (max_w + pad)
        canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
        h, w = img.shape[:2]
        canvas[:h, :w] = img
        sheet[y0 : y0 + max_h, x0 : x0 + max_w] = canvas
    return sheet


def run_static_probe(
    video_path: Path,
    meta: VideoMeta,
    cfg: ScreenSegmentationConfig,
    probe_offset_sec: float = 0.0,
) -> Tuple[List[QuadCandidate], List[np.ndarray], List[Dict[str, Any]]]:
    """Probe N seconds starting from probe_offset_sec to collect quad candidates."""
    ts_list = sample_probe_timestamps(
        meta.duration, cfg.static_probe_seconds, cfg.static_probe_count, offset=probe_offset_sec,
    )
    candidates: List[QuadCandidate] = []
    probe_visuals: List[np.ndarray] = []
    probe_rows: List[Dict[str, Any]] = []

    probe_window = min(meta.duration, cfg.static_probe_seconds)
    log(
        f"[probe] Sampling {len(ts_list)} frames from the first {probe_window:.2f}s only",
        cfg.verbose,
    )

    for t_sec in ts_list:
        ok, frame, frame_idx = read_frame_at_time(video_path, t_sec)
        if not ok or frame is None:
            probe_rows.append({
                "time_sec": float(t_sec), "frame_idx": -1,
                "detected": False, "reason": "read_failed",
            })
            continue

        cand = detect_screen_on_frame(frame, cfg, frame_idx=frame_idx, time_sec=t_sec)
        title = f"t={t_sec:.2f}s frame={frame_idx}"
        probe_visuals.append(annotate_probe_frame(frame, cand, title))

        if cand is not None:
            candidates.append(cand)
            probe_rows.append({
                "time_sec": float(t_sec), "frame_idx": int(frame_idx),
                "detected": True, "confidence": float(cand.confidence),
            })
        else:
            probe_rows.append({
                "time_sec": float(t_sec), "frame_idx": int(frame_idx),
                "detected": False, "reason": "no_quad",
            })

    return candidates, probe_visuals, probe_rows


def aggregate_fixed_quad_median(
    candidates: Sequence[QuadCandidate],
    mad_factor: float = 2.5,
) -> Quad:
    """Robust median aggregation with outlier rejection.

    Two-pass approach:
    1. Compute initial median across all candidates.
    2. For each candidate, compute max corner deviation from median.
    3. Reject candidates whose max deviation > mad_factor * MAD.
    4. Recompute median on the filtered set.
    """
    if not candidates:
        raise ValueError("No candidates to aggregate")

    all_pts = np.array(
        [quad_to_array(c.quad) for c in candidates], dtype=np.float64
    )  # (N, 4, 2)

    # Pass 1: initial median
    median_pts = np.median(all_pts, axis=0)  # (4, 2)

    if len(candidates) >= 4:
        # Per-candidate max corner deviation from median
        deviations = np.max(
            np.linalg.norm(all_pts - median_pts[None, :, :], axis=2), axis=1
        )  # (N,)
        med_dev = float(np.median(deviations))
        mad = float(np.median(np.abs(deviations - med_dev)))
        threshold = med_dev + mad_factor * max(mad, 1.0)

        keep_mask = deviations <= threshold
        filtered_pts = all_pts[keep_mask]

        if filtered_pts.shape[0] >= 3:
            median_pts = np.median(filtered_pts, axis=0)

    return order_quad_corners(median_pts.astype(np.float32))


def compute_dispersion_metrics(
    candidates: Sequence[QuadCandidate],
    fixed_quad: Optional[Quad] = None,
) -> QuadDispersionMetrics:
    """Compute scatter statistics across probe detections."""
    n = len(candidates)
    if n == 0:
        return QuadDispersionMetrics(
            corner_std_max_px=float("inf"),
            corner_std_mean_px=float("inf"),
            center_std_px=float("inf"),
            area_rel_std=float("inf"),
            aspect_ratio_std=float("inf"),
            num_samples=0,
            num_valid=0,
        )

    quad_arr = np.array(
        [quad_to_array(c.quad) for c in candidates], dtype=np.float64
    )  # (N, 4, 2)

    if fixed_quad is None:
        fixed_quad = aggregate_fixed_quad_median(candidates)
    fixed_arr = quad_to_array(fixed_quad).astype(np.float64)

    # Corner std: per-corner std of (x,y), then norm
    corner_residuals = quad_arr - fixed_arr[None, :, :]
    corner_std_per_corner = np.std(corner_residuals, axis=0)  # (4, 2)
    corner_norm_std = np.linalg.norm(corner_std_per_corner, axis=1)  # (4,)

    # Center std
    centers = np.mean(quad_arr, axis=1)  # (N, 2)
    center_std_xy = np.std(centers, axis=0)
    center_std_px = float(np.linalg.norm(center_std_xy))

    # Area relative std
    areas = np.array([c.area for c in candidates], dtype=np.float64)
    mean_area = float(np.mean(areas)) if areas.size else 0.0
    area_rel_std = float(np.std(areas) / max(mean_area, 1e-6))

    # Aspect ratio std
    aspects = np.array([c.aspect_ratio for c in candidates], dtype=np.float64)
    aspect_ratio_std = float(np.std(aspects))

    return QuadDispersionMetrics(
        corner_std_max_px=float(np.max(corner_norm_std)),
        corner_std_mean_px=float(np.mean(corner_norm_std)),
        center_std_px=center_std_px,
        area_rel_std=area_rel_std,
        aspect_ratio_std=aspect_ratio_std,
        num_samples=int(n),
        num_valid=int(n),
    )


def detect_static_scene(
    candidates: Sequence[QuadCandidate],
    cfg: ScreenSegmentationConfig,
) -> StaticSceneDecision:
    """Decide if the scene is stable enough for a single fixed quad."""
    fixed_quad = aggregate_fixed_quad_median(candidates, cfg.static_outlier_mad_factor) if candidates else None
    metrics = compute_dispersion_metrics(candidates, fixed_quad=fixed_quad)
    thresholds = {
        "static_min_detections": float(cfg.static_min_detections),
        "static_max_corner_std_px": float(cfg.static_max_corner_std_px),
        "static_max_center_std_px": float(cfg.static_max_center_std_px),
        "static_max_area_rel_std": float(cfg.static_max_area_rel_std),
        "static_max_aspect_ratio_std": float(cfg.static_max_aspect_ratio_std),
    }

    reasons: List[str] = []
    ok = True

    if len(candidates) < cfg.static_min_detections:
        ok = False
        reasons.append(
            f"valid detections {len(candidates)} < min {cfg.static_min_detections}"
        )
    if metrics.corner_std_max_px > cfg.static_max_corner_std_px:
        ok = False
        reasons.append(
            f"corner_std_max_px {metrics.corner_std_max_px:.4f} > {cfg.static_max_corner_std_px:.4f}"
        )
    if metrics.center_std_px > cfg.static_max_center_std_px:
        ok = False
        reasons.append(
            f"center_std_px {metrics.center_std_px:.4f} > {cfg.static_max_center_std_px:.4f}"
        )
    if metrics.area_rel_std > cfg.static_max_area_rel_std:
        ok = False
        reasons.append(
            f"area_rel_std {metrics.area_rel_std:.6f} > {cfg.static_max_area_rel_std:.6f}"
        )
    if metrics.aspect_ratio_std > cfg.static_max_aspect_ratio_std:
        ok = False
        reasons.append(
            f"aspect_ratio_std {metrics.aspect_ratio_std:.6f} > {cfg.static_max_aspect_ratio_std:.6f}"
        )

    reason = "all thresholds passed" if ok else "; ".join(reasons)

    return StaticSceneDecision(
        is_static_scene=bool(ok),
        reason=reason,
        metrics=metrics,
        thresholds_used=thresholds,
    )


# ============================================================
# Content start detection
# ============================================================

def find_content_start(
    video_path: Path,
    cfg: ScreenSegmentationConfig,
) -> float:
    """Scan phone video to find black-leader → content transition.

    Looks for the first frame where Y rises above 30 after a run of black
    frames (Y < 30).  Adds 3 seconds after the transition for camera
    stabilization before probing begins.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log("[content-start] cannot open video, falling back to t=0", cfg.verbose)
        return 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    scan_fps = 2.0
    step = 1.0 / scan_fps
    max_t = min(cfg.content_start_scan_max_sec, cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)

    last_black_t = None
    t = 0.0
    while t <= max_t:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            t += step
            continue
        # Use full frame for black detection (center crop mixes screen + room)
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_mean = float(ycc[:, :, 0].mean())
        cr_mean = float(ycc[:, :, 1].mean())

        if y_mean < 30:
            last_black_t = t
            t += step
            continue

        if last_black_t is not None:
            content_start = t + 3.0
            cap.release()
            log(f"[content-start] black->content transition at t={t:.1f}s, "
                f"probe from t={content_start:.1f}s (Y={y_mean:.1f}, Cr={cr_mean:.1f})", cfg.verbose)
            return content_start

        # No black seen yet — might be pre-leader ambient; keep scanning
        t += step

    cap.release()
    log("[content-start] no content detected, falling back to t=0", cfg.verbose)
    return 0.0


# ============================================================
# Temporal stability measurement
# ============================================================

def measure_temporal_stability(
    video_path: Path,
    fixed_quad: Quad,
    start_sec: float,
    target_w: int = 1920,
    target_h: int = 1080,
    n_frames: int = 30,
    verbose: bool = True,
) -> Tuple[float, bool]:
    """Measure consecutive-frame Cr correlation in center ROI after rectification.

    Returns (mean_corr, passes_threshold_0_70).
    """
    src = np.array(fixed_quad, dtype=np.float32)
    dst = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    H_mat, _ = cv2.findHomography(src, dst)
    if H_mat is None:
        log("[stability] cannot compute homography", verbose)
        return 0.0, False

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
    crops: List[np.ndarray] = []
    cy, cx, rs = target_h // 2, target_w // 2, 100
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        rect = cv2.warpPerspective(frame, H_mat, (target_w, target_h))
        ycc = cv2.cvtColor(rect, cv2.COLOR_BGR2YCrCb)
        crops.append(ycc[cy - rs:cy + rs, cx - rs:cx + rs, 1].flatten().astype(np.float32))
    cap.release()

    if len(crops) < 2:
        return 0.0, False

    corrs = [
        float(np.corrcoef(crops[i - 1], crops[i])[0, 1])
        for i in range(1, len(crops))
        if crops[i - 1].std() > 0 and crops[i].std() > 0
    ]
    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    passes = mean_corr >= 0.70
    log(f"[stability] consecutive_corr={mean_corr:.4f} ({'PASS' if passes else 'FAIL'})", verbose)
    return mean_corr, passes


# ============================================================
# FPS drift correction
# ============================================================

def compute_fps_drift_correction(
    phone_video_path: str,
    source_fps: float,
) -> Dict[str, Any]:
    """Compute FPS mismatch between phone and source video."""
    cap = cv2.VideoCapture(str(phone_video_path))
    phone_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    fps_ratio = phone_fps / source_fps
    drift_per_sec = source_fps - phone_fps
    drift_20min = drift_per_sec * 1200.0
    drift_20min_sec = abs(drift_20min) / phone_fps if phone_fps > 0 else 0.0

    return {
        "phone_fps": round(phone_fps, 4),
        "source_fps": round(source_fps, 4),
        "fps_ratio": round(fps_ratio, 6),
        "drift_per_second_frames": round(drift_per_sec, 6),
        "drift_at_1min_frames": round(drift_per_sec * 60, 2),
        "drift_at_20min_frames": round(drift_20min, 1),
        "drift_at_20min_seconds": round(drift_20min_sec, 2),
        "correction_needed": abs(fps_ratio - 1.0) > 0.0005,
        "note": "multiply session_time by fps_ratio to get phone_time",
    }


# ============================================================
# Source video comparison
# ============================================================

def compare_rectified_vs_source(
    phone_video_path: str,
    source_video_path: str,
    fixed_quad: Quad,
    session_start_phone_sec: float,
    fps_ratio: float = 1.0,
    n_frames: int = 10,
    target_w: int = 1920,
    target_h: int = 1080,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compare rectified phone frames against source to verify quad alignment."""
    src_pts = np.array(fixed_quad, dtype=np.float32)
    dst_pts = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    H_mat, _ = cv2.findHomography(src_pts, dst_pts)
    if H_mat is None:
        return {"error": "cannot compute homography", "mean_Cr_corr": 0.0, "alignment_quality": "ERROR"}

    cap_phone = cv2.VideoCapture(str(phone_video_path))
    cap_source = cv2.VideoCapture(str(source_video_path))
    if not cap_phone.isOpened() or not cap_source.isOpened():
        cap_phone.release()
        cap_source.release()
        return {"error": "cannot open video", "mean_Cr_corr": 0.0, "alignment_quality": "ERROR"}

    if output_dir is not None:
        comp_dir = Path(output_dir) / "comparison"
        comp_dir.mkdir(parents=True, exist_ok=True)
    else:
        comp_dir = None

    frame_metrics: List[Dict[str, Any]] = []
    for i in range(n_frames):
        phone_t = session_start_phone_sec + i * 1.0
        source_t = i * 1.0

        cap_phone.set(cv2.CAP_PROP_POS_MSEC, phone_t * 1000)
        ret_p, frame_p = cap_phone.read()
        cap_source.set(cv2.CAP_PROP_POS_MSEC, source_t * 1000)
        ret_s, frame_s = cap_source.read()
        if not ret_p or not ret_s:
            continue

        phone_rect = cv2.warpPerspective(frame_p, H_mat, (target_w, target_h))
        source_resized = cv2.resize(frame_s, (target_w, target_h))

        phone_Cr = cv2.cvtColor(phone_rect, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype(np.float64)
        source_Cr = cv2.cvtColor(source_resized, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype(np.float64)

        corr = float(np.corrcoef(phone_Cr.flatten(), source_Cr.flatten())[0, 1])
        mean_diff = float(abs(phone_Cr.mean() - source_Cr.mean()))
        std_ratio = float(phone_Cr.std() / (source_Cr.std() + 1e-6))

        frame_metrics.append({
            "phone_t": round(phone_t, 2), "source_t": round(source_t, 2),
            "Cr_corr": round(corr, 4), "Cr_mean_diff": round(mean_diff, 2),
            "Cr_std_ratio": round(std_ratio, 4),
        })

        if comp_dir is not None:
            diff_map = np.abs(phone_Cr - source_Cr).clip(0, 255).astype(np.uint8)
            diff_color = cv2.applyColorMap(diff_map, cv2.COLORMAP_JET)
            combined = np.hstack([phone_rect, source_resized, diff_color])
            cv2.imwrite(str(comp_dir / f"compare_{i:03d}.png"), combined)

    cap_phone.release()
    cap_source.release()

    if not frame_metrics:
        return {"error": "no frames compared", "mean_Cr_corr": 0.0, "alignment_quality": "ERROR"}

    mean_corr = float(np.mean([m["Cr_corr"] for m in frame_metrics]))
    mean_diff = float(np.mean([m["Cr_mean_diff"] for m in frame_metrics]))
    mean_std_ratio = float(np.mean([m["Cr_std_ratio"] for m in frame_metrics]))
    quality = "GOOD" if mean_corr > 0.5 else ("MARGINAL" if mean_corr > 0.3 else "POOR")

    log(f"[compare] mean_Cr_corr={mean_corr:.4f} quality={quality}", verbose)

    return {
        "mean_Cr_corr": round(mean_corr, 4),
        "mean_Cr_diff": round(mean_diff, 2),
        "mean_std_ratio": round(mean_std_ratio, 4),
        "alignment_quality": quality,
        "n_frames": len(frame_metrics),
        "frames": frame_metrics,
    }


# ============================================================
# Public API: estimate_fixed_quad (no side effects)
# ============================================================

def estimate_fixed_quad(
    video_path: Path,
    cfg: ScreenSegmentationConfig,
) -> FixedQuadResult:
    """Estimate a fixed quad from the beginning of a video.

    This is the primary entry point for v5_stream_decode.py and v5_diagnostics.py.
    No QC video is written. No preview frames are saved.
    Only probe + aggregate + static decision.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # --- Auto content start detection ---
    content_start_sec = 0.0
    if cfg.auto_find_content_start:
        content_start_sec = find_content_start(video_path, cfg)
        log(f"[seg] content detected at t={content_start_sec:.2f}s, probing from there", cfg.verbose)

    meta = probe_video(video_path)
    candidates, _, _ = run_static_probe(video_path, meta, cfg, probe_offset_sec=content_start_sec)
    probe_detection_rate = len(candidates) / max(cfg.static_probe_count, 1)

    if not candidates:
        raise RuntimeError(
            "No valid screen detections in the probe window. "
            "Cannot estimate fixed quad."
        )

    fixed_quad = aggregate_fixed_quad_median(candidates, cfg.static_outlier_mad_factor)
    static_decision = detect_static_scene(candidates, cfg)

    # --- Temporal stability ---
    stab_start = content_start_sec if content_start_sec > 0 else 0.0
    stab_val, stab_pass = measure_temporal_stability(
        video_path, fixed_quad, stab_start,
        cfg.target_width, cfg.target_height, verbose=cfg.verbose,
    )

    return FixedQuadResult(
        fixed_quad=fixed_quad,
        aggregation_method="median_per_corner_with_outlier_rejection",
        probe_candidates=candidates,
        dispersion_metrics=static_decision.metrics,
        static_decision=static_decision,
        probe_detection_rate=float(probe_detection_rate),
        content_start_sec=content_start_sec,
        temporal_stability=stab_val,
        temporal_stability_pass=stab_pass,
        temporal_stability_measured_at_sec=stab_start,
    )


# ============================================================
# Mode resolver
# ============================================================

def resolve_processing_mode(
    cfg: ScreenSegmentationConfig,
    static_decision: Optional[StaticSceneDecision],
) -> str:
    if cfg.mode == "dynamic":
        return "dynamic"
    if cfg.mode == "static":
        return "static"
    # auto: static only if scene actually passes thresholds
    if static_decision is not None and static_decision.is_static_scene:
        return "static"
    return "dynamic"


# ============================================================
# QC video writer (NEVER gbrp)
# ============================================================

class FFmpegSafeWriter:
    """Write rectified frames via ffmpeg for QC purposes only.

    Supported codecs:
        ffv1         — lossless, pix_fmt=bgr0, container=.mkv
        h264_yuv444p — near-lossless at crf=0, pix_fmt=yuv444p, container=.mp4

    NEVER uses libx264rgb. NEVER produces gbrp output.
    """

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        codec: str = "ffv1",
        ffmpeg_bin: str = "ffmpeg",
        preset: str = "ultrafast",
        crf: int = 0,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._closed = False

        base_args = [
            ffmpeg_bin, "-y",
            "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.6f}",
            "-i", "-",
            "-an",
        ]

        if codec == "ffv1":
            cmd = base_args + [
                "-c:v", "ffv1",
                "-pix_fmt", "bgr0",
                str(self.output_path),
            ]
        elif codec == "h264_yuv444p":
            cmd = base_args + [
                "-c:v", "libx264",
                "-preset", preset,
                "-crf", str(crf),
                "-pix_fmt", "yuv444p",
                str(self.output_path),
            ]
        else:
            raise ValueError(
                f"Unsupported QC codec: {codec!r}. Use 'ffv1' or 'h264_yuv444p'."
            )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if self.proc.stdin is None:
            raise RuntimeError("Failed to open ffmpeg stdin")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Writer already closed")
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
        self.proc.stdin.write(frame_bgr.tobytes())  # type: ignore[union-attr]

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        err = self.proc.stderr.read() if self.proc.stderr is not None else b""
        self.proc.wait()
        if self.proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg writer failed (rc={self.proc.returncode}): "
                + err.decode("utf-8", errors="ignore")
            )


# ============================================================
# Save / load outputs
# ============================================================

def save_fixed_quad_json(
    output_dir: Path,
    result: FixedQuadResult,
    mode_requested: str,
    mode_used: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    path = output_dir / "fixed_quad.json"
    payload: Dict[str, Any] = {
        "version": VERSION,
        "mode_requested": mode_requested,
        "mode_used": mode_used,
        "fixed_quad": result.fixed_quad,
        "aggregation_method": result.aggregation_method,
        "probe_detection_rate": result.probe_detection_rate,
        "content_start_sec": result.content_start_sec,
        "temporal_stability": result.temporal_stability,
        "temporal_stability_pass": result.temporal_stability_pass,
        "temporal_stability_measured_at_sec": result.temporal_stability_measured_at_sec,
        "dispersion_metrics": result.dispersion_metrics,
        "static_decision": result.static_decision,
        "probe_candidates": result.probe_candidates,
    }
    if extra:
        payload.update(extra)
    save_json(path, payload)
    return path


def load_fixed_quad_json(path: Path) -> FixedQuadResult:
    """Load a previously saved fixed_quad.json back into a FixedQuadResult.

    This is the primary API for v5_stream_decode.py to load a pre-computed quad.
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    fq = raw["fixed_quad"]
    fixed_quad: Quad = (
        (float(fq[0][0]), float(fq[0][1])),
        (float(fq[1][0]), float(fq[1][1])),
        (float(fq[2][0]), float(fq[2][1])),
        (float(fq[3][0]), float(fq[3][1])),
    )

    dm = raw["dispersion_metrics"]
    dispersion = QuadDispersionMetrics(
        corner_std_max_px=float(dm["corner_std_max_px"]),
        corner_std_mean_px=float(dm["corner_std_mean_px"]),
        center_std_px=float(dm["center_std_px"]),
        area_rel_std=float(dm["area_rel_std"]),
        aspect_ratio_std=float(dm["aspect_ratio_std"]),
        num_samples=int(dm["num_samples"]),
        num_valid=int(dm["num_valid"]),
    )

    sd = raw["static_decision"]
    sd_metrics_raw = sd["metrics"]
    sd_metrics = QuadDispersionMetrics(
        corner_std_max_px=float(sd_metrics_raw["corner_std_max_px"]),
        corner_std_mean_px=float(sd_metrics_raw["corner_std_mean_px"]),
        center_std_px=float(sd_metrics_raw["center_std_px"]),
        area_rel_std=float(sd_metrics_raw["area_rel_std"]),
        aspect_ratio_std=float(sd_metrics_raw["aspect_ratio_std"]),
        num_samples=int(sd_metrics_raw["num_samples"]),
        num_valid=int(sd_metrics_raw["num_valid"]),
    )
    static_decision = StaticSceneDecision(
        is_static_scene=bool(sd["is_static_scene"]),
        reason=str(sd["reason"]),
        metrics=sd_metrics,
        thresholds_used={str(k): float(v) for k, v in sd["thresholds_used"].items()},
    )

    probe_candidates: List[QuadCandidate] = []
    for pc in raw.get("probe_candidates", []):
        probe_candidates.append(QuadCandidate(
            frame_idx=int(pc["frame_idx"]),
            time_sec=float(pc["time_sec"]),
            tl=(float(pc["tl"][0]), float(pc["tl"][1])),
            tr=(float(pc["tr"][0]), float(pc["tr"][1])),
            br=(float(pc["br"][0]), float(pc["br"][1])),
            bl=(float(pc["bl"][0]), float(pc["bl"][1])),
            confidence=float(pc["confidence"]),
            method=str(pc["method"]),
            area=float(pc["area"]),
            aspect_ratio=float(pc["aspect_ratio"]),
        ))

    return FixedQuadResult(
        fixed_quad=fixed_quad,
        aggregation_method=str(raw.get("aggregation_method", "median_per_corner")),
        probe_candidates=probe_candidates,
        dispersion_metrics=dispersion,
        static_decision=static_decision,
        probe_detection_rate=float(raw.get("probe_detection_rate", 0.0)),
    )


def save_dispersion_json(output_dir: Path, decision: StaticSceneDecision) -> Path:
    path = output_dir / "quad_dispersion.json"
    save_json(path, decision)
    return path


def save_probe_contact_sheet_file(
    output_dir: Path, visuals: Sequence[np.ndarray]
) -> Optional[Path]:
    if not visuals:
        return None
    path = output_dir / "probe_frames.jpg"
    sheet = build_contact_sheet(visuals, cols=3, pad=8)
    cv2.imwrite(str(path), sheet)
    return path


def save_preview_frame(
    preview_dir: Path, frame_idx: int, frame_bgr: np.ndarray
) -> Path:
    preview_dir.mkdir(parents=True, exist_ok=True)
    path = preview_dir / f"rect_{frame_idx:06d}.jpg"
    cv2.imwrite(str(path), frame_bgr)
    return path


def default_qc_video_name(codec: str) -> str:
    return "qc_rectified.mkv" if codec == "ffv1" else "qc_rectified.mp4"


# ============================================================
# Static path (QC export only)
# ============================================================

def process_static_mode(
    video_path: Path,
    output_dir: Path,
    meta: VideoMeta,
    cfg: ScreenSegmentationConfig,
    fixed_result: FixedQuadResult,
) -> Tuple[QCOutputs, int]:
    """Apply one fixed homography to all frames. QC path only.

    The fixed quad was already estimated during probe. Here we just
    warp every frame through the same H matrix for visual inspection
    and/or QC video export.
    """
    qc_outputs = QCOutputs()
    preview_dir = output_dir / "preview"
    frames_warped_qc = 0

    # Pre-compute homography ONCE
    H = compute_homography(fixed_result.fixed_quad, cfg.target_width, cfg.target_height)

    writer: Optional[FFmpegSafeWriter] = None
    if cfg.export_qc_video:
        qc_name = cfg.qc_video_name or default_qc_video_name(cfg.qc_codec)
        qc_path = output_dir / qc_name
        writer = FFmpegSafeWriter(
            qc_path,
            width=cfg.target_width,
            height=cfg.target_height,
            fps=meta.fps,
            codec=cfg.qc_codec,
            ffmpeg_bin=cfg.ffmpeg_bin,
            preset=cfg.ffmpeg_preset,
            crf=cfg.ffmpeg_crf,
        )
        qc_outputs.qc_video_path = str(qc_path)

    if cfg.save_preview_frames:
        qc_outputs.preview_dir = str(preview_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rectified = warp_frame_with_homography(
                frame, H, cfg.target_width, cfg.target_height
            )
            frames_warped_qc += 1

            if writer is not None:
                writer.write(rectified)
            if cfg.save_preview_frames and (
                frame_idx % max(1, cfg.preview_every_n_frames) == 0
            ):
                save_preview_frame(preview_dir, frame_idx, rectified)

            frame_idx += 1
            if cfg.max_frames is not None and frame_idx >= cfg.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # Truthful log: this is NOT detection rate
    log(
        f"[static] Applied one fixed homography to {frames_warped_qc} frame(s) for QC. "
        f"This is quad-applied count, not detection rate.",
        cfg.verbose,
    )
    return qc_outputs, frames_warped_qc


# ============================================================
# Dynamic path
# ============================================================

def process_dynamic_mode(
    video_path: Path,
    output_dir: Path,
    meta: VideoMeta,
    cfg: ScreenSegmentationConfig,
) -> Tuple[QCOutputs, str, int, int, int]:
    """Per-frame detection with temporal smoothing and QC export."""
    qc_outputs = QCOutputs()
    preview_dir = output_dir / "preview"
    quads_trace_path = output_dir / "dynamic_quads_trace.json"

    writer: Optional[FFmpegSafeWriter] = None
    if cfg.export_qc_video:
        qc_name = cfg.qc_video_name or default_qc_video_name(cfg.qc_codec)
        qc_path = output_dir / qc_name
        writer = FFmpegSafeWriter(
            qc_path,
            width=cfg.target_width,
            height=cfg.target_height,
            fps=meta.fps,
            codec=cfg.qc_codec,
            ffmpeg_bin=cfg.ffmpeg_bin,
            preset=cfg.ffmpeg_preset,
            crf=cfg.ffmpeg_crf,
        )
        qc_outputs.qc_video_path = str(qc_path)

    if cfg.save_preview_frames:
        qc_outputs.preview_dir = str(preview_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    trace_rows: List[Dict[str, Any]] = []
    frames_processed = 0
    detect_attempts = 0
    frames_detected = 0
    frames_warped_qc = 0
    last_quad: Optional[Quad] = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx = frames_processed
            t_sec = frame_idx / max(meta.fps, 1e-6)

            cand: Optional[QuadCandidate] = None
            attempted = frame_idx % cfg.dynamic_detect_every_n_frames == 0
            if attempted:
                detect_attempts += 1
                cand = detect_screen_on_frame(
                    frame, cfg, frame_idx=frame_idx, time_sec=t_sec
                )

            used_quad: Optional[Quad] = None
            status = "miss"

            if cand is not None:
                frames_detected += 1
                new_quad = cand.quad
                if last_quad is not None:
                    jump = quad_jump_px(last_quad, new_quad)
                    if jump > cfg.max_frame_jump_px:
                        # Excessive jump: blend conservatively (mostly keep previous)
                        used_quad = smooth_quad(
                            last_quad, new_quad, cfg.dynamic_conservative_blend
                        )
                    else:
                        # Normal: standard EMA blend
                        used_quad = smooth_quad(
                            last_quad, new_quad, cfg.temporal_smooth_alpha
                        )
                else:
                    used_quad = new_quad
                last_quad = used_quad
                status = "detected"
            elif cfg.reuse_last_quad_on_miss and last_quad is not None:
                used_quad = last_quad
                status = "reused_last_quad"

            trace_rows.append({
                "frame_idx": int(frame_idx),
                "time_sec": float(t_sec),
                "attempted": bool(attempted),
                "status": status,
                "quad": used_quad,
                "confidence": None if cand is None else float(cand.confidence),
            })

            if used_quad is not None and (
                writer is not None or cfg.save_preview_frames
            ):
                rectified = warp_frame_with_quad(
                    frame, used_quad, cfg.target_width, cfg.target_height
                )
                frames_warped_qc += 1
                if writer is not None:
                    writer.write(rectified)
                if cfg.save_preview_frames and (
                    frame_idx % max(1, cfg.preview_every_n_frames) == 0
                ):
                    save_preview_frame(preview_dir, frame_idx, rectified)

            frames_processed += 1
            if cfg.max_frames is not None and frames_processed >= cfg.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    save_json(quads_trace_path, trace_rows)
    rate = frames_detected / max(detect_attempts, 1)
    log(
        f"[dynamic] detect_attempts={detect_attempts}, detected={frames_detected}, "
        f"actual_detection_rate={rate:.3f}, qc_frames_warped={frames_warped_qc}",
        cfg.verbose,
    )
    return qc_outputs, str(quads_trace_path), frames_processed, frames_detected, frames_warped_qc


# ============================================================
# Main orchestration
# ============================================================

def process_video(
    input_path: Path,
    output_dir: Path,
    cfg: ScreenSegmentationConfig,
) -> ScreenSegmentationRunResult:
    """Full pipeline: probe → decide mode → (static|dynamic) → save results."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.validate()

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    meta = probe_video(input_path)
    log(f"[meta] {to_jsonable(meta)}", cfg.verbose)

    fixed_quad_result: Optional[FixedQuadResult] = None
    warnings: List[str] = []
    qc_outputs = QCOutputs()
    dynamic_quads_saved: Optional[str] = None
    frames_processed = 0
    frames_detected = 0
    detection_rate = 0.0
    frames_warped_qc = 0

    static_decision: Optional[StaticSceneDecision] = None
    probe_contact_path: Optional[Path] = None

    # ── Content start detection ──
    content_start_sec = 0.0
    if cfg.auto_find_content_start:
        content_start_sec = find_content_start(input_path, cfg)

    # ── Probe phase (for auto and static modes) ──
    if cfg.mode in {"auto", "static"}:
        candidates, probe_visuals, probe_rows = run_static_probe(
            input_path, meta, cfg, probe_offset_sec=content_start_sec,
        )
        probe_detection_rate = len(candidates) / max(cfg.static_probe_count, 1)
        save_json(output_dir / "probe_trace.json", probe_rows)

        if cfg.save_probe_contact_sheet and probe_visuals:
            probe_contact_path = save_probe_contact_sheet_file(
                output_dir, probe_visuals
            )

        if candidates:
            fixed_quad = aggregate_fixed_quad_median(
                candidates, cfg.static_outlier_mad_factor
            )
            static_decision = detect_static_scene(candidates, cfg)

            # Temporal stability at content start
            stab_start = content_start_sec if content_start_sec > 0 else 0.0
            stab_val, stab_pass = measure_temporal_stability(
                input_path, fixed_quad, stab_start,
                cfg.target_width, cfg.target_height, verbose=cfg.verbose,
            )

            fixed_quad_result = FixedQuadResult(
                fixed_quad=fixed_quad,
                aggregation_method="median_per_corner_with_outlier_rejection",
                probe_candidates=candidates,
                dispersion_metrics=static_decision.metrics,
                static_decision=static_decision,
                probe_detection_rate=float(probe_detection_rate),
                content_start_sec=content_start_sec,
                temporal_stability=stab_val,
                temporal_stability_pass=stab_pass,
                temporal_stability_measured_at_sec=stab_start,
            )

            save_fixed_quad_json(
                output_dir, fixed_quad_result, cfg.mode,
                resolve_processing_mode(cfg, static_decision),
            )
            save_dispersion_json(output_dir, static_decision)

            log(
                f"[probe] valid_detections={len(candidates)}/{cfg.static_probe_count} "
                f"(probe_detection_rate={probe_detection_rate:.3f})",
                cfg.verbose,
            )
            log(
                "[probe] dispersion: "
                f"corner_std_max={static_decision.metrics.corner_std_max_px:.4f}px, "
                f"corner_std_mean={static_decision.metrics.corner_std_mean_px:.4f}px, "
                f"center_std={static_decision.metrics.center_std_px:.4f}px, "
                f"area_rel_std={static_decision.metrics.area_rel_std:.6f}, "
                f"aspect_std={static_decision.metrics.aspect_ratio_std:.6f}",
                cfg.verbose,
            )

            if static_decision.is_static_scene:
                log(
                    f"[probe] Static scene PASSED: {static_decision.reason}",
                    cfg.verbose,
                )
            else:
                warn = (
                    f"Static scene FAILED thresholds: {static_decision.reason}"
                )
                warnings.append(warn)
                log(f"[warning] {warn}", cfg.verbose)
        else:
            static_decision = detect_static_scene([], cfg)
            warn = "No valid probe detections in initial static probe"
            warnings.append(warn)
            save_dispersion_json(output_dir, static_decision)
            log(f"[warning] {warn}", cfg.verbose)

    # ── Mode resolution ──
    mode_used = resolve_processing_mode(cfg, static_decision)
    log(f"[mode] requested={cfg.mode}, chosen={mode_used}", cfg.verbose)

    if (
        cfg.mode == "static"
        and static_decision is not None
        and not static_decision.is_static_scene
    ):
        warn = (
            "Forced static mode is active even though static scene did NOT pass "
            "thresholds. Fixed quad is saved, but the run is not validated as a "
            "stable static scene. Decode quality may suffer."
        )
        warnings.append(warn)
        log(f"[WARNING] {warn}", cfg.verbose)

    # ── Processing ──
    if mode_used == "static":
        if fixed_quad_result is None:
            raise RuntimeError(
                "Static path requested/chosen, but no fixed quad could be "
                "estimated from the initial probe"
            )
        qc_outputs, frames_warped_qc = process_static_mode(
            input_path, output_dir, meta, cfg, fixed_quad_result
        )
        frames_processed = (
            meta.frame_count
            if cfg.max_frames is None
            else min(meta.frame_count, cfg.max_frames)
        )
        frames_detected = len(fixed_quad_result.probe_candidates)
        detection_rate = fixed_quad_result.probe_detection_rate
    else:
        (
            qc_outputs,
            dynamic_quads_saved,
            frames_processed,
            frames_detected,
            frames_warped_qc,
        ) = process_dynamic_mode(input_path, output_dir, meta, cfg)
        detection_rate = frames_detected / max(frames_processed, 1)

    if probe_contact_path is not None:
        qc_outputs.probe_contact_sheet_path = str(probe_contact_path)

    # ── Assemble result ──
    result = ScreenSegmentationRunResult(
        input_video=str(input_path),
        output_dir=str(output_dir),
        mode_requested=cfg.mode,
        mode_used=mode_used,
        video_meta=meta,
        frames_processed=int(frames_processed),
        frames_detected=int(frames_detected),
        detection_rate=float(detection_rate),
        frames_warped_qc=int(frames_warped_qc),
        fixed_quad_result=fixed_quad_result,
        dynamic_quads_saved=dynamic_quads_saved,
        qc_outputs=qc_outputs,
        warnings=warnings,
    )
    save_json(output_dir / "run_manifest.json", result)

    # ── Final log ──
    if mode_used == "static":
        log(
            f"[done/static] probe_detection_rate={detection_rate:.3f}, "
            f"quad_applied_to={frames_warped_qc} frames (QC), "
            f"warnings={len(warnings)}",
            cfg.verbose,
        )
    else:
        log(
            f"[done/dynamic] actual_detection_rate={detection_rate:.3f}, "
            f"qc_frames_warped={frames_warped_qc}, "
            f"warnings={len(warnings)}",
            cfg.verbose,
        )

    return result


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "VWM-2293 Screen Segmentation v5 — Fixed Quad Tool.\n"
            "Detect screen boundaries, estimate robust fixed quad, "
            "optionally export QC rectified video."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", "-i", required=True, help="Path to input phone-recorded video")
    p.add_argument("--output-dir", "-o", required=True, help="Output directory for all artifacts")

    g_mode = p.add_argument_group("mode")
    g_mode.add_argument("--mode", default="auto", choices=["auto", "static", "dynamic"])
    g_mode.add_argument("--target-width", type=int, default=1920)
    g_mode.add_argument("--target-height", type=int, default=1080)

    g_det = p.add_argument_group("detection")
    g_det.add_argument("--brightness-percentile", type=float, default=85.0)
    g_det.add_argument("--brightness-morph-size", type=int, default=15)
    g_det.add_argument("--canny-low", type=int, default=30)
    g_det.add_argument("--canny-high", type=int, default=120)
    g_det.add_argument("--edge-dilate-size", type=int, default=3)
    g_det.add_argument("--min-area-frac", type=float, default=0.05)
    g_det.add_argument("--max-area-frac", type=float, default=0.95)
    g_det.add_argument("--approx-epsilon-frac", type=float, default=0.02)
    g_det.add_argument("--max-candidates", type=int, default=20)
    g_det.add_argument("--corner-refine-window", type=int, default=11)

    g_score = p.add_argument_group("scoring weights")
    g_score.add_argument("--w-area", type=float, default=0.20)
    g_score.add_argument("--w-rectangularity", type=float, default=0.25)
    g_score.add_argument("--w-convexity", type=float, default=0.15)
    g_score.add_argument("--w-brightness", type=float, default=0.25)
    g_score.add_argument("--w-edge-density", type=float, default=0.15)

    g_static = p.add_argument_group("static probe")
    g_static.add_argument("--static-probe-seconds", type=float, default=12.0)
    g_static.add_argument("--static-probe-count", type=int, default=15)
    g_static.add_argument("--static-min-detections", type=int, default=8)
    g_static.add_argument("--static-max-corner-std-px", type=float, default=8.0)
    g_static.add_argument("--static-max-center-std-px", type=float, default=4.0)
    g_static.add_argument("--static-max-area-rel-std", type=float, default=0.015)
    g_static.add_argument("--static-max-aspect-ratio-std", type=float, default=0.04)
    g_static.add_argument("--static-outlier-mad-factor", type=float, default=2.5)

    g_dyn = p.add_argument_group("dynamic mode")
    g_dyn.add_argument("--temporal-smooth-alpha", type=float, default=0.7)
    g_dyn.add_argument("--max-frame-jump-px", type=float, default=80.0)
    g_dyn.add_argument("--dynamic-detect-every-n-frames", type=int, default=1)
    g_dyn.add_argument("--dynamic-conservative-blend", type=float, default=0.15)
    g_dyn.add_argument("--reuse-last-quad-on-miss", action="store_true")
    g_dyn.add_argument("--no-reuse-last-quad-on-miss", dest="reuse_last_quad_on_miss", action="store_false")
    p.set_defaults(reuse_last_quad_on_miss=True)

    g_qc = p.add_argument_group("QC output")
    g_qc.add_argument("--save-probe-contact-sheet", action="store_true")
    g_qc.add_argument("--no-save-probe-contact-sheet", dest="save_probe_contact_sheet", action="store_false")
    p.set_defaults(save_probe_contact_sheet=True)
    g_qc.add_argument("--save-preview-frames", action="store_true")
    g_qc.add_argument("--preview-every-n-frames", type=int, default=300)
    g_qc.add_argument("--export-qc-video", action="store_true")
    g_qc.add_argument("--qc-codec", choices=["ffv1", "h264_yuv444p"], default="ffv1")
    g_qc.add_argument("--qc-video-name", default="")
    g_qc.add_argument("--ffmpeg-bin", default="ffmpeg")
    g_qc.add_argument("--ffmpeg-preset", default="ultrafast")
    g_qc.add_argument("--ffmpeg-crf", type=int, default=0)

    g_content = p.add_argument_group("content start detection")
    g_content.add_argument("--auto-find-content-start", action="store_true",
                           help="Scan for actual screen content before probing")
    g_content.add_argument("--content-start-scan-max-sec", type=float, default=60.0)
    g_content.add_argument("--content-start-cr-threshold", type=float, default=100.0)
    g_content.add_argument("--content-start-min-run-sec", type=float, default=1.0)

    g_fps = p.add_argument_group("FPS drift correction")
    g_fps.add_argument("--source-fps", type=float, default=None,
                       help="FPS of the original watermarked video (e.g. 29.97)")
    g_fps.add_argument("--session-manifest", type=str, default=None,
                       help="Path to session_manifest.json for corrected segment times")

    g_compare = p.add_argument_group("source video comparison")
    g_compare.add_argument("--source-video", type=str, default=None,
                           help="Path to watermarked source video for alignment verification")
    g_compare.add_argument("--compare-start-sec", type=float, default=5.0,
                           help="When content starts on phone (default: auto-detected)")
    g_compare.add_argument("--comparison-n-frames", type=int, default=10)

    g_misc = p.add_argument_group("limits")
    g_misc.add_argument("--max-frames", type=int, default=None)
    g_misc.add_argument("--quiet", action="store_true")

    return p


def config_from_args(args: argparse.Namespace) -> ScreenSegmentationConfig:
    qc_video_name = args.qc_video_name.strip() or default_qc_video_name(args.qc_codec)
    return ScreenSegmentationConfig(
        mode=args.mode,
        target_width=args.target_width,
        target_height=args.target_height,
        brightness_percentile=args.brightness_percentile,
        brightness_morph_size=args.brightness_morph_size,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        edge_dilate_size=args.edge_dilate_size,
        min_area_frac=args.min_area_frac,
        max_area_frac=args.max_area_frac,
        approx_epsilon_frac=args.approx_epsilon_frac,
        max_candidates=args.max_candidates,
        w_area=args.w_area,
        w_rectangularity=args.w_rectangularity,
        w_convexity=args.w_convexity,
        w_brightness=args.w_brightness,
        w_edge_density=args.w_edge_density,
        corner_refine_window=args.corner_refine_window,
        static_probe_seconds=args.static_probe_seconds,
        static_probe_count=args.static_probe_count,
        static_min_detections=args.static_min_detections,
        static_max_corner_std_px=args.static_max_corner_std_px,
        static_max_center_std_px=args.static_max_center_std_px,
        static_max_area_rel_std=args.static_max_area_rel_std,
        static_max_aspect_ratio_std=args.static_max_aspect_ratio_std,
        static_outlier_mad_factor=args.static_outlier_mad_factor,
        temporal_smooth_alpha=args.temporal_smooth_alpha,
        max_frame_jump_px=args.max_frame_jump_px,
        dynamic_detect_every_n_frames=args.dynamic_detect_every_n_frames,
        dynamic_conservative_blend=args.dynamic_conservative_blend,
        reuse_last_quad_on_miss=args.reuse_last_quad_on_miss,
        save_probe_contact_sheet=args.save_probe_contact_sheet,
        save_preview_frames=args.save_preview_frames,
        preview_every_n_frames=args.preview_every_n_frames,
        export_qc_video=args.export_qc_video,
        qc_codec=args.qc_codec,
        qc_video_name=qc_video_name,
        ffmpeg_bin=args.ffmpeg_bin,
        ffmpeg_preset=args.ffmpeg_preset,
        ffmpeg_crf=args.ffmpeg_crf,
        auto_find_content_start=args.auto_find_content_start,
        content_start_scan_max_sec=args.content_start_scan_max_sec,
        content_start_cr_threshold=args.content_start_cr_threshold,
        content_start_min_run_sec=args.content_start_min_run_sec,
        source_fps=args.source_fps,
        compare_with_source=args.source_video is not None,
        source_video_path=args.source_video,
        session_manifest_path=args.session_manifest,
        comparison_n_frames=args.comparison_n_frames,
        comparison_start_sec=args.compare_start_sec,
        max_frames=args.max_frames,
        verbose=not args.quiet,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    result = process_video(Path(args.input), Path(args.output_dir), cfg)

    # --- Post-processing: FPS drift + source comparison ---
    output_dir = Path(args.output_dir)
    fq_path = output_dir / "fixed_quad.json"
    extra_data: Dict[str, Any] = {}

    # FPS drift correction
    if cfg.source_fps is not None:
        fps_drift = compute_fps_drift_correction(args.input, cfg.source_fps)
        extra_data["fps_drift"] = fps_drift
        log(f"[fps] phone={fps_drift['phone_fps']:.4f} source={fps_drift['source_fps']:.4f} "
            f"ratio={fps_drift['fps_ratio']:.6f}", cfg.verbose)
        log(f"[fps] drift at 20min = {fps_drift['drift_at_20min_frames']:.1f} frames "
            f"= {fps_drift['drift_at_20min_seconds']:.2f}s", cfg.verbose)
        if fps_drift["correction_needed"]:
            log("[fps] CORRECTION NEEDED", cfg.verbose)

        # Compute corrected segment times if manifest provided
        if cfg.session_manifest_path is not None:
            try:
                manifest = json.loads(Path(cfg.session_manifest_path).read_text(encoding="utf-8"))
                ratio = fps_drift["fps_ratio"]
                corrected = []
                for seg in manifest.get("segments", []):
                    corrected.append({
                        "kind": seg.get("kind", ""),
                        "bits": seg.get("bits"),
                        "session_start": seg.get("start", 0),
                        "session_end": seg.get("end", 0),
                        "phone_start": round(seg.get("start", 0) * ratio, 3),
                        "phone_end": round(seg.get("end", 0) * ratio, 3),
                    })
                extra_data["corrected_segment_times"] = corrected
            except Exception as e:
                log(f"[fps] manifest correction failed: {e}", cfg.verbose)

    # Source video comparison
    if cfg.compare_with_source and cfg.source_video_path and result.fixed_quad_result:
        fqr = result.fixed_quad_result
        start = fqr.content_start_sec if fqr.content_start_sec > 0 else cfg.comparison_start_sec
        fps_ratio = extra_data.get("fps_drift", {}).get("fps_ratio", 1.0)
        comp = compare_rectified_vs_source(
            args.input, cfg.source_video_path, fqr.fixed_quad,
            session_start_phone_sec=start,
            fps_ratio=fps_ratio,
            n_frames=cfg.comparison_n_frames,
            target_w=cfg.target_width,
            target_h=cfg.target_height,
            output_dir=output_dir,
            verbose=cfg.verbose,
        )
        extra_data["source_comparison"] = comp

    # Re-save fixed_quad.json with extra data if we have any
    if extra_data and fq_path.exists():
        try:
            existing = json.loads(fq_path.read_text(encoding="utf-8"))
            existing.update(extra_data)
            fq_path.write_text(
                json.dumps(existing, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            log(f"[save] failed to update fixed_quad.json: {e}", cfg.verbose)

    print(json.dumps(to_jsonable(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
