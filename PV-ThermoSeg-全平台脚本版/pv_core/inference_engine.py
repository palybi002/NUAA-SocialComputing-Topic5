"""
Unified Cross-Platform UAV PV Infrared Instance Segmentation Inference Engine.
Supports BOTH:
  - Pure ONNX Runtime backend (zero PyTorch dependency, runs on any Windows/Linux PC)
  - PyTorch / Ultralytics GPU & CPU backend (auto-enabled when torch + ultralytics are installed)
"""

from __future__ import annotations

import base64
import importlib.util
import io
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from pv_core.thermal_analysis import analyze_hotspots, estimate_ironbow_thermal_map


SEVERITY_COLORS_RGB = {
    "L3": (255, 45, 85),    # Vivid crimson-red (High risk)
    "L2": (0, 145, 255),    # Vivid electric blue (Moderate - pops against orange/yellow IR)
    "L1": (0, 230, 180),    # Vivid cyan-mint (Mild - pops against orange/yellow IR)
}


def get_app_root() -> Path:
    """Resolve application root reliably in source mode and PyInstaller frozen bundles (Windows & Linux)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def apply_thermal_clahe(image_rgb: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply luminance-only CLAHE in CIE-LAB space to boost local thermal contrast without distorting Ironbow hue."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge([l_enh, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def apply_robustness_perturbation(
    image_rgb: np.ndarray,
    mode: str = "none",
    severity: float = 0.5,
) -> np.ndarray:
    """Apply synthetic UAV thermal degradations (kept for evaluation scripts)."""
    sev = float(np.clip(severity, 0.0, 1.0))
    if mode == "none" or sev <= 0.0:
        return image_rgb.copy()

    img = image_rgb.astype(np.float32)
    if mode == "gaussian_noise":
        rng = np.random.default_rng(42)
        sigma = 6.0 + 26.0 * sev
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    if mode == "low_contrast":
        alpha = 1.0 - 0.55 * sev
        mean_val = np.mean(img, axis=(0, 1), keepdims=True)
        return np.clip(mean_val + alpha * (img - mean_val), 0, 255).astype(np.uint8)

    if mode == "motion_blur":
        k = int(round(3 + 10 * sev)) | 1
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(image_rgb, -1, kernel)

    if mode == "brightness_shift":
        return np.clip(img - 45.0 * sev, 0, 255).astype(np.uint8)

    return image_rgb.copy()


def _box_iou_and_ios(b1: List[float], b2: List[float]) -> Tuple[float, float]:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    iou = inter / (a1 + a2 - inter)
    ios = inter / min(a1, a2)
    return iou, ios


def _merge_tiled_detections(
    dets: List[Dict[str, Any]],
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.65,
) -> List[Dict[str, Any]]:
    """NMS + IoS-based merging for overlapping SAHI tile detections."""
    if not dets:
        return []
    ordered = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        merged = False
        for existing in kept:
            iou, ios = _box_iou_and_ios(cand["bbox"], existing["bbox"])
            if iou >= iou_thresh or ios >= ios_thresh:
                if existing.get("mask") is not None and cand.get("mask") is not None:
                    existing["mask"] = np.maximum(existing["mask"], cand["mask"])
                eb, cb = existing["bbox"], cand["bbox"]
                existing["bbox"] = [min(eb[0], cb[0]), min(eb[1], cb[1]), max(eb[2], cb[2]), max(eb[3], cb[3])]
                existing["confidence"] = max(existing["confidence"], cand["confidence"])
                existing["polygon"] = None
                merged = True
                break
        if not merged:
            kept.append(cand)
    return kept


class PVInferenceEngine:
    """Cross-platform lazy-loading inference manager supporting PyTorch GPU/CPU and zero-PyTorch ONNX Runtime."""

    def __init__(self, weights_dir: Optional[str | Path] = None, device: Optional[str] = None):
        self.project_root = get_app_root()
        self.weights_dir = Path(weights_dir) if weights_dir else self.project_root / "weights"
        self.device = device
        self.has_torch_yolo = _has_module("torch") and _has_module("ultralytics")
        self.has_onnx = _has_module("onnxruntime")
        self._models: Dict[str, Any] = {}
        self._catalog: Dict[str, Dict[str, Any]] = self._discover_models()

    def _cuda_ready(self) -> bool:
        if not self.has_torch_yolo:
            return False
        if self.device == "cpu":
            return False
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _discover_models(self) -> Dict[str, Dict[str, Any]]:
        available: Dict[str, Dict[str, Any]] = {}
        cuda_ok = self._cuda_ready()

        # Three standardized models available across BOTH Script (GPU/CPU) and Windows EXE (ONNX) editions:
        specs = [
            (
                "pv_tinyseg",
                "PV-TinySeg-YOLO (Ours)",
                "Ours · 微热斑增强",
                "P2高清分割头 + 坐标注意力 + P5剪枝",
                "【本文模型 Ours】针对航拍热斑 97.9% 为小目标的特点，新增 P2/4 微目标分割头、剪除冗余 P5/32 大目标分支，并嵌入自研 ThermalCoordAtt 双路坐标注意力与局部热高通残差。参数量仅 2.07M（较传统基线压缩 79.5%），掩码召回率提升 +14.26%（达 85.98%）。",
                "pv_tinyseg_yolo.pt",
                "pv_tinyseg_yolo.onnx",
            ),
            (
                "yolo11n_vanilla",
                "YOLO11n-seg (Baseline)",
                "基线1 · 轻量网络",
                "标准 P3-P5 轻量实例分割基线",
                "【轻量对比基线】标准 YOLO11n-seg 三尺度分割结构（2.86M 参数），推理速度快，但缺少 P2 微目标特征层与光伏阵列坐标注意力；与本文模型（Ours, 2.07M）相比，对组件边缘极微热斑存在一定漏检（召回率 77.54% vs Ours 85.98%）。",
                "yolo11n_seg_vanilla.pt",
                "yolo11n_seg_vanilla.onnx",
            ),
            (
                "baseline_yolo11s",
                "YOLO11s-seg (Baseline)",
                "基线2 · 传统标准",
                "数据集原始中量级分割基线",
                "【传统对比基线】数据集原始 YOLO11s-seg 模型（10.08M 参数），冗余的大目标分支消耗了大量算力；与本文模型（Ours, 2.07M）相比，体积大近 5 倍，且受限于 P3/8 下采样步长，细小热斑漏检较多（召回率 71.72% vs Ours 85.98%）。",
                "baseline_yolo11s_seg.pt",
                "baseline_yolo11s_seg.onnx",
            ),
        ]

        for key, title, badge, desc, intro, pt_name, onnx_name in specs:
            pt_p = self.weights_dir / pt_name
            onnx_p = self.weights_dir / onnx_name

            chosen_path: Optional[Path] = None
            backend = "onnx"
            if cuda_ok and pt_p.exists():
                chosen_path = pt_p
                backend = "pytorch"
            elif self.has_onnx and onnx_p.exists():
                chosen_path = onnx_p
                backend = "onnx"
            elif self.has_torch_yolo and pt_p.exists():
                chosen_path = pt_p
                backend = "pytorch"

            if chosen_path is not None:
                available[key] = {
                    "display_name": f"{title} [{badge}]",
                    "short_name": title,
                    "badge": badge,
                    "desc": desc,
                    "intro": intro,
                    "is_ours": key == "pv_tinyseg",
                    "path": chosen_path,
                    "path_str": str(chosen_path),
                    "backend": backend,
                    "arch": f"{desc} ({'CUDA PyTorch' if backend == 'pytorch' and cuda_ok else backend.upper()})",
                    "size_mb": round(chosen_path.stat().st_size / (1024 * 1024), 2),
                }
        return available

    def runtime_summary(self) -> Dict[str, Any]:
        device_label = "CPU (ONNX Runtime)"
        cuda_ok = False
        if self.has_torch_yolo and self.device != "cpu":
            try:
                import torch

                if torch.cuda.is_available():
                    cuda_ok = True
                    device_label = f"GPU · {torch.cuda.get_device_name(0)}"
                elif not self.has_onnx:
                    device_label = "CPU (PyTorch)"
            except Exception:
                pass
        return {
            "cuda_available": cuda_ok,
            "device": device_label,
            "backends": [b for b, ok in (("ONNXRuntime", self.has_onnx), ("PyTorch", self.has_torch_yolo)) if ok],
        }

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        self._catalog = self._discover_models()
        return {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in self._catalog.items()}

    def get_model(self, model_key: str) -> Tuple[str, str, Any]:
        self._catalog = self._discover_models()
        if model_key not in self._catalog:
            if not self._catalog:
                raise FileNotFoundError(
                    f"未在 {self.weights_dir} 找到可用模型权重，请确认已放置 pv_tinyseg_yolo.onnx 或 pv_tinyseg_yolo.pt。"
                )
            model_key = next(iter(self._catalog))

        info = self._catalog[model_key]
        backend = info["backend"]
        if model_key not in self._models:
            if backend == "onnx":
                from pv_core.onnx_backend import ONNXSegModel

                self._models[model_key] = ONNXSegModel(info["path_str"])
            else:
                from pv_core.custom_modules import register_custom_modules
                from ultralytics import YOLO

                register_custom_modules()
                self._models[model_key] = YOLO(info["path_str"])
        return model_key, backend, self._models[model_key]

    def _run_single(
        self,
        backend: str,
        model: Any,
        img_rgb: np.ndarray,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> List[Dict[str, Any]]:
        if backend == "onnx":
            return model.predict(img_rgb, conf=conf, iou=iou, imgsz=imgsz)

        h, w = img_rgb.shape[:2]
        pil_img = Image.fromarray(img_rgb)
        results = model.predict(
            source=pil_img,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
            retina_masks=True,
        )
        dets: List[Dict[str, Any]] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return dets

        res = results[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        masks_data = res.masks.data.cpu().numpy() if (res.masks is not None and res.masks.data is not None) else None

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
            bin_mask = None
            poly = None
            if masks_data is not None and i < len(masks_data):
                m = masks_data[i]
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                bin_mask = (m > 0.5).astype(np.uint8)
                if res.masks.xy is not None and i < len(res.masks.xy) and len(res.masks.xy[i]) >= 3:
                    poly = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in res.masks.xy[i]]
            dets.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(confs[i]),
                    "class_id": int(clss[i]),
                    "class_name": "hotspot",
                    "mask": bin_mask,
                    "polygon": poly,
                }
            )
        return dets

    def _run_sahi_tiled(
        self,
        backend: str,
        model: Any,
        img_rgb: np.ndarray,
        conf: float,
        iou: float,
        tile_size: int = 640,
        overlap: float = 0.25,
    ) -> List[Dict[str, Any]]:
        h, w = img_rgb.shape[:2]
        all_dets: List[Dict[str, Any]] = []
        full_imgsz = 1280 if max(h, w) >= 960 else 640
        all_dets.extend(self._run_single(backend, model, img_rgb, conf=conf, iou=iou, imgsz=full_imgsz))

        eff_tile = min(tile_size, max(384, min(h, w) // 2 + 128)) if max(h, w) < tile_size * 1.15 else tile_size
        stride = max(128, int(eff_tile * (1.0 - overlap)))

        xs = list(range(0, max(1, w - eff_tile + 1), stride))
        if not xs or xs[-1] + eff_tile < w:
            xs.append(max(0, w - eff_tile))
        ys = list(range(0, max(1, h - eff_tile + 1), stride))
        if not ys or ys[-1] + eff_tile < h:
            ys.append(max(0, h - eff_tile))

        for y0 in ys:
            for x0 in xs:
                x1, y1 = min(w, x0 + eff_tile), min(h, y0 + eff_tile)
                crop = img_rgb[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                if ch < 32 or cw < 32:
                    continue
                tile_dets = self._run_single(backend, model, crop, conf=conf, iou=iou, imgsz=640)
                for td in tile_dets:
                    bx1, by1, bx2, by2 = td["bbox"]
                    full_mask = None
                    if td.get("mask") is not None:
                        full_mask = np.zeros((h, w), dtype=np.uint8)
                        tm = td["mask"]
                        if tm.shape[:2] != (ch, cw):
                            tm = cv2.resize(tm, (cw, ch), interpolation=cv2.INTER_NEAREST)
                        full_mask[y0:y1, x0:x1] = tm
                    poly = [[round(pt[0] + x0, 1), round(pt[1] + y0, 1)] for pt in td["polygon"]] if td.get("polygon") else None
                    all_dets.append(
                        {
                            "bbox": [bx1 + x0, by1 + y0, bx2 + x0, by2 + y0],
                            "confidence": td["confidence"],
                            "class_id": td["class_id"],
                            "class_name": "hotspot",
                            "mask": full_mask,
                            "polygon": poly,
                        }
                    )
        return _merge_tiled_detections(all_dets, iou_thresh=0.45, ios_thresh=0.65)

    def predict(
        self,
        image_rgb: np.ndarray,
        model_key: str = "pv_tinyseg",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 1280,
        use_sahi: bool = False,
        tile_size: int = 640,
        overlap: float = 0.25,
        use_clahe: bool = False,
        t_min_c: float = 20.0,
        t_max_c: float = 85.0,
    ) -> Dict[str, Any]:
        resolved_key, backend, model = self.get_model(model_key)
        model_input = apply_thermal_clahe(image_rgb) if use_clahe else image_rgb

        t0 = time.perf_counter()
        if use_sahi:
            raw_dets = self._run_sahi_tiled(backend, model, model_input, conf=conf, iou=iou, tile_size=tile_size, overlap=overlap)
            infer_mode = f"切片融合模式 (tile={tile_size})"
        else:
            raw_dets = self._run_single(backend, model, model_input, conf=conf, iou=iou, imgsz=imgsz)
            infer_mode = f"全图直推 (imgsz={imgsz})"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        analysis = analyze_hotspots(image_rgb=image_rgb, detections=raw_dets, t_min_c=t_min_c, t_max_c=t_max_c)

        return {
            "model_key": resolved_key,
            "model_name": self._catalog[resolved_key]["display_name"],
            "model_arch": self._catalog[resolved_key]["arch"],
            "model_size_mb": self._catalog[resolved_key]["size_mb"],
            "backend": backend,
            "infer_mode": infer_mode,
            "use_clahe": use_clahe,
            "latency_ms": round(latency_ms, 2),
            "analysis": analysis,
            "raw_detections": raw_dets,
        }


def render_inspection_overlay(
    image_rgb: np.ndarray,
    analysis: Dict[str, Any],
    show_masks: bool = True,
    show_boxes: bool = True,
    show_labels: bool = True,
    mask_alpha: float = 0.42,
) -> np.ndarray:
    """Draw severity-coded segmentation polygons, bounding boxes, and collision-free badges."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    scale = max(0.55, min(1.3, max(h, w) / 1100.0))
    thickness = max(2, int(round(2.5 * scale)))

    if show_masks:
        overlay = canvas.copy()
        for spot in analysis.get("hotspots", []):
            color = SEVERITY_COLORS_RGB.get(spot["severity_code"], (0, 230, 180))
            poly = spot.get("polygon", [])
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=max(1, thickness - 1))
        canvas = cv2.addWeighted(overlay, mask_alpha, canvas, 1.0 - mask_alpha, 0)

    placed_labels: List[Tuple[int, int, int, int]] = []
    for spot in analysis.get("hotspots", []):
        color = SEVERITY_COLORS_RGB.get(spot["severity_code"], (0, 230, 180))
        x1, y1, x2, y2 = [int(round(v)) for v in spot["bbox"]]
        if show_boxes:
            cv2.rectangle(canvas, (max(0, x1 - 1), max(0, y1 - 1)), (min(w - 1, x2 + 1), min(h - 1, y2 + 1)), (15, 15, 25), thickness + 2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if show_labels:
            tag = f"#{spot['id']} {spot['severity_code']} +{spot['est_delta_temp_c']}C ({spot['confidence']:.2f})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.46 * scale
            (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, max(1, int(round(1.5 * scale))))
            lx = min(max(4, x1), max(4, w - tw - 10))
            box_h = th + baseline + 8
            candidates_y = [y1 - 6, y2 + th + 10, y1 - 6 - box_h, y2 + th + 10 + box_h, y1 - 6 - 2 * box_h]
            chosen_ly = candidates_y[0]
            for cy in candidates_y:
                if cy - th - 4 < 2 or cy + baseline + 2 > h - 2:
                    continue
                rect = (lx - 3, cy - th - 4, lx + tw + 4, cy + baseline + 2)
                if not any(not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3]) for r in placed_labels):
                    chosen_ly = cy
                    break
                chosen_ly = cy
            chosen_ly = max(th + 6, min(h - baseline - 4, chosen_ly))
            placed_labels.append((lx - 3, chosen_ly - th - 4, lx + tw + 4, chosen_ly + baseline + 2))
            cv2.rectangle(canvas, (lx - 3, chosen_ly - th - 4), (lx + tw + 4, chosen_ly + baseline + 2), (18, 22, 34), -1)
            cv2.rectangle(canvas, (lx - 3, chosen_ly - th - 4), (lx + tw + 4, chosen_ly + baseline + 2), color, 1)
            cv2.putText(canvas, tag, (lx, chosen_ly), font, font_scale, (255, 255, 255), max(1, int(round(1.4 * scale))), cv2.LINE_AA)

    return canvas


def extract_hotspot_crops(
    image_rgb: np.ndarray,
    analysis: Dict[str, Any],
    pad: int = 36,
    out_size: int = 192,
    max_crops: int = 8,
) -> List[Dict[str, Any]]:
    """Extract crisp square magnified diagnostic crops (Left: Original+Contour, Right: Local Turbo Thermal Map)."""
    h, w = image_rgb.shape[:2]
    thermal_map = estimate_ironbow_thermal_map(image_rgb)
    crops = []
    for spot in analysis.get("hotspots", [])[:max_crops]:
        x1, y1, x2, y2 = [int(round(v)) for v in spot["bbox"]]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = max(pad, max(x2 - x1, y2 - y1))
        side = min(2 * half, h, w)
        rx1 = max(0, min(w - side, cx - side // 2))
        ry1 = max(0, min(h - side, cy - side // 2))
        rx2, ry2 = rx1 + side, ry1 + side
        roi = image_rgb[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue

        roi_up = cv2.resize(roi, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        scale_f = out_size / float(max(1, side))

        color = SEVERITY_COLORS_RGB.get(spot["severity_code"], (0, 230, 180))
        poly = spot.get("polygon", [])
        pts = None
        if len(poly) >= 3:
            pts = np.array([[(p[0] - rx1) * scale_f, (p[1] - ry1) * scale_f] for p in poly], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(roi_up, [pts], isClosed=True, color=(15, 15, 25), thickness=4, lineType=cv2.LINE_AA)
            cv2.polylines(roi_up, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        t_roi = thermal_map[ry1:ry2, rx1:rx2]
        t_norm = ((t_roi - t_roi.min()) / (t_roi.max() - t_roi.min() + 1e-5) * 255).astype(np.uint8)
        t_color = cv2.cvtColor(cv2.applyColorMap(t_norm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        t_up = cv2.resize(t_color, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        if pts is not None:
            cv2.polylines(t_up, [pts], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

        sep = np.full((out_size, 3, 3), 24, dtype=np.uint8)
        combined = np.concatenate([roi_up, sep, t_up], axis=1)
        crops.append({"spot": spot, "image": combined})
    return crops


def encode_image_b64(image_rgb: np.ndarray, quality: int = 88) -> str:
    pil = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")
