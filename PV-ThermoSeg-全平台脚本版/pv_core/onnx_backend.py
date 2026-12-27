"""
Zero-PyTorch Pure ONNX Runtime Inference Backend for PV-TinySeg-YOLO.
Enables ultra-lightweight cross-platform deployment on Windows and Linux laptops
using only onnxruntime + opencv-python-headless + numpy (no 2.5 GB PyTorch needed!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _letterbox(
    img_rgb: np.ndarray,
    new_shape: int = 1280,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img_rgb.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        resized = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


class ONNXSegModel:
    """Self-contained ONNX Runtime YOLO-seg inference wrapper (Windows & Linux compatible)."""

    def __init__(self, onnx_path: str | Path, num_masks: int = 32):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.num_masks = num_masks

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=sess_opts, providers=providers)
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        # Detect whether spatial dimensions are fixed or dynamic
        self.fixed_imgsz = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else None

    def predict(
        self,
        img_rgb: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 1280,
    ) -> List[Dict[str, Any]]:
        orig_h, orig_w = img_rgb.shape[:2]
        run_sz = self.fixed_imgsz if self.fixed_imgsz is not None else int(imgsz)
        # Ensure multiple of 32
        run_sz = max(320, int(round(run_sz / 32) * 32))

        padded, ratio, (dw, dh) = _letterbox(img_rgb, new_shape=run_sz)
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32) / 255.0
        blob = blob[None, ...]  # (1, 3, H, W)

        outputs = self.session.run(None, {self.input_name: blob})
        preds = outputs[0][0]   # (4 + nc + nm, N) -> e.g. (37, 134400)
        protos = outputs[1][0]  # (nm, mh, mw)     -> e.g. (32, 640, 640)

        preds = preds.T  # (N, 4 + nc + nm)
        nc = preds.shape[1] - 4 - self.num_masks
        if nc <= 0:
            return []

        cls_scores = preds[:, 4 : 4 + nc]
        scores = np.max(cls_scores, axis=1)
        cls_ids = np.argmax(cls_scores, axis=1)

        keep_mask = scores >= float(conf)
        if not np.any(keep_mask):
            return []

        preds = preds[keep_mask]
        scores = scores[keep_mask]
        cls_ids = cls_ids[keep_mask]

        # Pre-limit top candidates before NMS for fast CPU execution
        if len(scores) > 1000:
            top_idx = np.argpartition(scores, -1000)[-1000:]
            preds, scores, cls_ids = preds[top_idx], scores[top_idx], cls_ids[top_idx]

        # cx, cy, w, h -> x1, y1, x2, y2 in letterboxed coordinates
        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes_lb = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)
        mask_coeffs = preds[:, 4 + nc :]

        keep_indices = _nms_xyxy(boxes_lb, scores, float(iou))
        if not keep_indices:
            return []

        boxes_lb = boxes_lb[keep_indices]
        scores = scores[keep_indices]
        cls_ids = cls_ids[keep_indices]
        mask_coeffs = mask_coeffs[keep_indices]  # (K, 32)

        # Decode prototype masks: (K, 32) @ (32, mh*mw) -> (K, mh, mw)
        nm, mh, mw = protos.shape
        raw_masks = mask_coeffs @ protos.reshape(nm, -1)
        raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -30.0, 30.0)))
        raw_masks = raw_masks.reshape(-1, mh, mw)

        # Unpad region in proto coordinates
        scale_x = mw / float(run_sz)
        scale_y = mh / float(run_sz)
        px1 = max(0, int(round(dw * scale_x)))
        py1 = max(0, int(round(dh * scale_y)))
        px2 = min(mw, int(round((run_sz - dw) * scale_x)))
        py2 = min(mh, int(round((run_sz - dh) * scale_y)))

        dets: List[Dict[str, Any]] = []
        for i in range(len(scores)):
            # Map bbox back to original image coordinates
            x1 = float(np.clip((boxes_lb[i, 0] - dw) / ratio, 0.0, orig_w))
            y1 = float(np.clip((boxes_lb[i, 1] - dh) / ratio, 0.0, orig_h))
            x2 = float(np.clip((boxes_lb[i, 2] - dw) / ratio, 0.0, orig_w))
            y2 = float(np.clip((boxes_lb[i, 3] - dh) / ratio, 0.0, orig_h))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue

            # Crop proto to bbox region, unpad, and resize to original image
            m_proto = raw_masks[i]
            m_unpad = m_proto[py1:py2, px1:px2]
            if m_unpad.size == 0:
                m_unpad = m_proto
            m_full = cv2.resize(m_unpad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

            # Constrain mask strictly within detected bounding box (standard YOLO-seg behavior)
            bin_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
            ix2, iy2 = min(orig_w, int(np.ceil(x2))), min(orig_h, int(np.ceil(y2)))
            bin_mask[iy1:iy2, ix1:ix2] = (m_full[iy1:iy2, ix1:ix2] > 0.5).astype(np.uint8)

            poly = None
            contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                eps = 0.015 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
                if len(approx) >= 3:
                    poly = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in approx]

            dets.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(scores[i]),
                    "class_id": int(cls_ids[i]),
                    "class_name": "hotspot",
                    "mask": bin_mask,
                    "polygon": poly,
                }
            )
        return dets
