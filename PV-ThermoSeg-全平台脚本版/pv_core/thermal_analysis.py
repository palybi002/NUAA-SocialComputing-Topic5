"""
Physics-guided Ironbow thermal intensity estimation, local panel-ring contrast analysis,
IEC TS 62446-3 inspired severity grading, and fault-pattern tagging for UAV PV inspection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Piecewise control points along DJI/FLIR Ironbow thermographic colormap (RGB, 0..255)
_IRONBOW_CONTROL_RGB = np.array(
    [
        [0, 0, 10],       # 0.00 - coldest background
        [24, 0, 96],      # 0.14 - deep indigo
        [88, 0, 148],     # 0.28 - purple
        [165, 16, 138],   # 0.42 - magenta
        [222, 66, 48],    # 0.56 - crimson-orange
        [248, 140, 0],    # 0.70 - orange (typical warm PV panel)
        [255, 206, 10],   # 0.84 - bright yellow
        [255, 248, 175],  # 0.94 - pale yellow-white
        [255, 255, 255],  # 1.00 - white hot core
    ],
    dtype=np.float32,
)
_IRONBOW_STOPS = np.array([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.94, 1.00], dtype=np.float32)


def _build_ironbow_lut(n: int = 256) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, n, dtype=np.float32)
    lut = np.stack(
        [np.interp(grid, _IRONBOW_STOPS, _IRONBOW_CONTROL_RGB[:, c]) for c in range(3)],
        axis=1,
    )
    return lut  # (256, 3) float32 RGB


_IRONBOW_LUT = _build_ironbow_lut(128)
_IRONBOW_VALS = np.linspace(0.0, 1.0, len(_IRONBOW_LUT), dtype=np.float32)


def estimate_ironbow_thermal_map(image_rgb: np.ndarray) -> np.ndarray:
    """
    Map an Ironbow-colored (or grayscale) thermal RGB image to a normalized relative thermal index [0, 1].
    Uses nearest-point projection onto the Ironbow RGB curve (fast vectorized LUT on downsampled colors
    or chunked Euclidean distance) blended with perceptual luminance for robustness across palettes.
    """
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.float32) / 255.0

    h, w, _ = image_rgb.shape
    # Quantize RGB to 5-bit per channel (32x32x32 = 32768 table) cached once for O(1) lookup!
    lut_3d = _get_quantized_ironbow_3d_lut()
    r = (image_rgb[:, :, 0] >> 3).astype(np.int32)
    g = (image_rgb[:, :, 1] >> 3).astype(np.int32)
    b = (image_rgb[:, :, 2] >> 3).astype(np.int32)
    t_iron = lut_3d[r, g, b]

    # Blend slightly with luminance to remain smooth even on white-hot or non-Ironbow grayscale thermal images
    luma = (
        0.299 * image_rgb[:, :, 0].astype(np.float32)
        + 0.587 * image_rgb[:, :, 1].astype(np.float32)
        + 0.114 * image_rgb[:, :, 2].astype(np.float32)
    ) / 255.0

    # Check if image is approximately grayscale (e.g. WhiteHot/BlackHot thermal camera)
    chroma = np.mean(np.max(image_rgb, axis=2).astype(np.float32) - np.min(image_rgb, axis=2).astype(np.float32))
    if chroma < 12.0:
        return np.clip(luma, 0.0, 1.0)

    return np.clip(0.82 * t_iron + 0.18 * luma, 0.0, 1.0)


_QUANTIZED_3D_LUT: Optional[np.ndarray] = None


def _get_quantized_ironbow_3d_lut() -> np.ndarray:
    global _QUANTIZED_3D_LUT
    if _QUANTIZED_3D_LUT is not None:
        return _QUANTIZED_3D_LUT
    levels = np.arange(32, dtype=np.float32) * 8.0 + 4.0
    rr, gg, bb = np.meshgrid(levels, levels, levels, indexing="ij")
    pts = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=1)  # (32768, 3)
    # Distance to 128 Ironbow LUT entries
    diff = pts[:, None, :] - _IRONBOW_LUT[None, :, :]  # (32768, 128, 3)
    dist2 = np.sum(diff * diff, axis=2)
    nearest_idx = np.argmin(dist2, axis=1)
    _QUANTIZED_3D_LUT = _IRONBOW_VALS[nearest_idx].reshape(32, 32, 32).astype(np.float32)
    return _QUANTIZED_3D_LUT


@dataclass
class HotspotDiagnosis:
    id: int
    class_name: str
    confidence: float
    bbox: List[float]                # [x1, y1, x2, y2] in pixels
    center: List[float]              # [cx, cy]
    area_px: int
    area_ratio_pct: float            # % of full image
    peak_thermal_idx: float          # 0..1
    mean_thermal_idx: float          # 0..1
    local_baseline_idx: float        # surrounding panel ring median
    delta_thermal_idx: float         # peak - local_baseline
    thermal_zscore: float            # (p95 - ring_mean) / ring_std
    est_peak_temp_c: float           # relative calibrated estimate
    est_delta_temp_c: float          # estimated delta T above local panel
    panel_context_ratio: float       # fraction of ring on warm PV panel
    severity_level: str              # "L3-高危" | "L2-中危" | "L1-轻度"
    severity_code: str               # "L3" | "L2" | "L1"
    fault_pattern: str               # Pattern tag in Chinese
    maintenance_advice: str
    polygon: List[List[float]]       # Simplified polygon [[x, y], ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_pv_panel_mask(thermal_map: np.ndarray) -> np.ndarray:
    """Estimate warm PV module area (excludes cold inter-row gaps/ground)."""
    # In Ironbow UAV scenes, warm panels typically occupy thermal_idx >= 0.55
    mask = (thermal_map >= 0.55).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def analyze_hotspots(
    image_rgb: np.ndarray,
    detections: List[Dict[str, Any]],
    t_min_c: float = 20.0,
    t_max_c: float = 85.0,
    cluster_radius_px: float = 65.0,
) -> Dict[str, Any]:
    """
    Perform physics-guided thermal diagnostics on segmented/detected hotspots.

    Each item in `detections` should contain:
        - bbox: [x1, y1, x2, y2]
        - confidence: float
        - class_name: str
        - mask: optional 2D uint8/bool array (H, W)
        - polygon: optional list of [x, y]
    """
    h, w = image_rgb.shape[:2]
    total_px = float(h * w)
    thermal_map = estimate_ironbow_thermal_map(image_rgb)
    panel_mask = estimate_pv_panel_mask(thermal_map)
    panel_px = int(np.sum(panel_mask > 0))
    panel_coverage_pct = round(100.0 * panel_px / total_px, 2) if total_px > 0 else 0.0
    temp_span = max(1.0, float(t_max_c - t_min_c))

    # Precompute centers for cluster detection
    centers = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

    # Scale cluster radius relative to image diagonal (base 1280x1280)
    diag_scale = math.hypot(w, h) / math.hypot(1280.0, 1280.0)
    eff_cluster_r = cluster_radius_px * max(0.5, diag_scale)

    diagnoses: List[HotspotDiagnosis] = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
        ix2, iy2 = min(w, int(math.ceil(x2))), min(h, int(math.ceil(y2)))
        bw, bh = max(1, ix2 - ix1), max(1, iy2 - iy1)

        mask = det.get("mask")
        if mask is not None and mask.shape[:2] == (h, w) and np.any(mask > 0):
            bin_mask = (mask > 0).astype(np.uint8)
        else:
            bin_mask = np.zeros((h, w), dtype=np.uint8)
            bin_mask[iy1:iy2, ix1:ix2] = 1

        area_px = int(np.sum(bin_mask > 0))
        if area_px == 0:
            bin_mask[iy1:max(iy1 + 1, iy2), ix1:max(ix1 + 1, ix2)] = 1
            area_px = int(np.sum(bin_mask > 0))

        # Work on local ROI crop for speed
        pad = max(16, int(1.2 * max(bw, bh)))
        rx1, ry1 = max(0, ix1 - pad), max(0, iy1 - pad)
        rx2, ry2 = min(w, ix2 + pad), min(h, iy2 + pad)

        roi_t = thermal_map[ry1:ry2, rx1:rx2]
        roi_m = bin_mask[ry1:ry2, rx1:rx2]

        spot_vals = roi_t[roi_m > 0]
        peak_idx = float(np.max(spot_vals))
        p95_idx = float(np.percentile(spot_vals, 95))
        mean_idx = float(np.mean(spot_vals))

        # Build local surrounding ring (exclude 2px inner halo around hotspot)
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ring_r = max(9, int(0.8 * max(bw, bh)) | 1)
        ring_r = min(ring_r, 41)
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_r, ring_r))
        inner = cv2.dilate(roi_m, k_inner, iterations=1)
        outer = cv2.dilate(roi_m, k_outer, iterations=1)
        ring = (outer > 0) & (inner == 0)

        ring_vals = roi_t[ring]
        if ring_vals.size == 0:
            ring_vals = roi_t[roi_m == 0]
        if ring_vals.size == 0:
            ring_vals = np.array([0.70], dtype=np.float32)

        warm_ring = ring_vals[ring_vals >= 0.50]
        panel_context_ratio = float(warm_ring.size / max(1, ring_vals.size))
        ref_vals = warm_ring if warm_ring.size >= 12 else ring_vals

        local_baseline = float(np.median(ref_vals))
        ring_std = float(np.std(ref_vals))
        delta_idx = max(0.0, peak_idx - local_baseline)
        zscore = (p95_idx - float(np.mean(ref_vals))) / (ring_std + 0.015)

        est_peak_temp = t_min_c + peak_idx * temp_span
        est_delta_temp = delta_idx * temp_span

        # IEC TS 62446-3 inspired relative severity classification
        if est_delta_temp >= 16.0 or (peak_idx >= 0.92 and zscore >= 3.0) or delta_idx >= 0.24:
            sev_code = "L3"
            sev_level = "L3-高危"
            advice = "建议优先派单现场复核与检修（疑似二极管失效、严重电池片隐裂或接线盒过热）"
        elif est_delta_temp >= 8.0 or (peak_idx >= 0.86 and zscore >= 1.8) or delta_idx >= 0.12:
            sev_code = "L2"
            sev_level = "L2-中危"
            advice = "建议纳入周期运维计划并安排清洁/电性能排查（疑似局部热斑或微裂纹）"
        else:
            sev_code = "L1"
            sev_level = "L1-轻度"
            advice = "建议持续无人机巡检跟踪温升趋势（轻度温升/局部阴影影响）"

        # Spatial fault pattern classification
        cx, cy = centers[idx]
        neighbors = sum(
            1
            for j, (ox, oy) in enumerate(centers)
            if j != idx and math.hypot(cx - ox, cy - oy) <= eff_cluster_r
        )
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if neighbors >= 1:
            pattern = f"集群热斑 (邻域共{neighbors + 1}处)"
        elif panel_context_ratio < 0.58:
            pattern = "边缘/接线盒型异常"
        elif aspect >= 2.2:
            pattern = "条带/旁路型温升"
        else:
            pattern = "单点电池片热斑"

        poly = det.get("polygon")
        if not poly:
            contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                eps = 0.02 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
                poly = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in approx]
            else:
                poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        diagnoses.append(
            HotspotDiagnosis(
                id=idx + 1,
                class_name="hotspot",
                confidence=round(float(det["confidence"]), 4),
                bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                center=[round(cx, 1), round(cy, 1)],
                area_px=area_px,
                area_ratio_pct=round(100.0 * area_px / total_px, 4),
                peak_thermal_idx=round(peak_idx, 3),
                mean_thermal_idx=round(mean_idx, 3),
                local_baseline_idx=round(local_baseline, 3),
                delta_thermal_idx=round(delta_idx, 3),
                thermal_zscore=round(float(zscore), 2),
                est_peak_temp_c=round(est_peak_temp, 1),
                est_delta_temp_c=round(est_delta_temp, 1),
                panel_context_ratio=round(panel_context_ratio, 2),
                severity_level=sev_level,
                severity_code=sev_code,
                fault_pattern=pattern,
                maintenance_advice=advice,
                polygon=poly,
            )
        )

    # Sort by severity (L3 -> L2 -> L1), then delta_temp desc, then confidence desc
    sev_order = {"L3": 0, "L2": 1, "L1": 2}
    diagnoses.sort(key=lambda d: (sev_order[d.severity_code], -d.est_delta_temp_c, -d.confidence))
    for new_id, d in enumerate(diagnoses, start=1):
        d.id = new_id

    counts = {
        "total": len(diagnoses),
        "L3": sum(1 for d in diagnoses if d.severity_code == "L3"),
        "L2": sum(1 for d in diagnoses if d.severity_code == "L2"),
        "L1": sum(1 for d in diagnoses if d.severity_code == "L1"),
    }
    total_defect_px = sum(d.area_px for d in diagnoses)
    defect_to_panel_pct = round(100.0 * total_defect_px / max(1, panel_px), 4) if panel_px > 0 else 0.0

    # Health score (0..100)
    penalty = counts["L3"] * 12.0 + counts["L2"] * 5.0 + counts["L1"] * 2.0 + min(20.0, defect_to_panel_pct * 25.0)
    health_score = round(max(0.0, 100.0 - penalty), 1)
    if counts["L3"] > 0 or health_score < 60:
        station_status = "高风险告警 (需优先检修)"
    elif counts["L2"] > 0 or health_score < 85:
        station_status = "中度异常 (建议计划运维)"
    elif counts["total"] > 0:
        station_status = "轻度异常 (持续监测)"
    else:
        station_status = "运行正常 (未检出热斑)"

    return {
        "image_size": [w, h],
        "calibration_temp_range_c": [t_min_c, t_max_c],
        "panel_coverage_pct": panel_coverage_pct,
        "total_defect_area_px": total_defect_px,
        "defect_to_panel_ratio_pct": defect_to_panel_pct,
        "severity_counts": counts,
        "health_score": health_score,
        "station_status": station_status,
        "max_est_delta_temp_c": round(max((d.est_delta_temp_c for d in diagnoses), default=0.0), 1),
        "hotspots": [d.to_dict() for d in diagnoses],
    }
