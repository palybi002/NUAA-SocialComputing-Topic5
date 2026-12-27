"""
Reproducible Training, Ablation, Robustness Benchmarking, and ONNX Export Script
for PV-ThermoSeg-Lite (Topic 5: UAV Infrared PV Hotspot Instance Segmentation).

Trains & benchmarks 3 models on identical train/val splits (rb-seg, imgsz=1280):
  1. Baseline YOLO11s-seg (dataset-provided best.pt, 10.08M params, 20.7 MB)
  2. Ablation Vanilla YOLO11n-seg (standard P3-P5 heads, 2.88M params)
  3. Ours PV-TinySeg-YOLO (P2/4 micro-hotspot head + pruned P5/32 + ThermalCoordAtt, 2.07M params)

Also runs automated robustness stress-tests (Gaussian Noise, Low Contrast, Motion Blur)
and exports results/benchmark_summary.json + weights/pv_tinyseg_yolo.onnx.
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pv_core.custom_modules import register_custom_modules
from pv_core.inference_engine import apply_robustness_perturbation

register_custom_modules()
from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.segment.val import SegmentationValidator  # noqa: E402
from ultralytics.utils import ops  # noqa: E402


class StrideAwareSegmentationValidator(SegmentationValidator):
    """
    Stride-aware segmentation validator for P2/4 high-resolution mask prototype heads.
    Ultralytics's default SegmentationValidator hardcodes `imgsz = [4 * x for x in proto.shape[2:]]`,
    assuming every segmentation model starts at P3/8 (proto stride 4). For PV-TinySeg-YOLO (P2/4,
    proto stride 2), this uses the true input image shape and native mask resolution for fair,
    apple-to-apple evaluation across all architectures.
    """

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self._last_imgsz = tuple(batch["img"].shape[2:])
        return batch

    def postprocess(self, preds):
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = super(SegmentationValidator, self).postprocess(preds[0])
        imgsz = getattr(self, "_last_imgsz", tuple(4 * x for x in proto.shape[2:]))
        for i, pred in enumerate(preds):
            coefficient = pred.pop("extra")
            if not len(pred["cls"]):
                pred["masks"] = torch.empty((0, *imgsz), dtype=torch.uint8, device=proto.device)
                continue
            pred["masks"] = ops.process_mask_native(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return preds

    def _prepare_batch(self, batch):
        self.process = ops.process_mask_native
        yield from super()._prepare_batch(batch)

DATASET_ROOT = Path("/home/ubuntu/shwork/dataset/rb-seg")
DATA_YAML = PROJECT_ROOT / "configs" / "rb_seg.yaml"
CUSTOM_YAML = PROJECT_ROOT / "configs" / "pv_tinyseg_yolo.yaml"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = PROJECT_ROOT / "runs_exp"


def compute_gflops(model: YOLO, imgsz: int = 640) -> float:
    try:
        from ultralytics.utils.torch_utils import get_flops

        return round(float(get_flops(model.model, imgsz=imgsz)), 2)
    except Exception:
        return 0.0


def measure_gpu_latency_ms(model: YOLO, val_images: List[Path], imgsz: int = 1280) -> float:
    """Measure average GPU single-image inference latency (ms) after warmup."""
    imgs = [Image.open(p).convert("RGB") for p in val_images[:12]]
    # Warmup
    for _ in range(3):
        model.predict(imgs[0], imgsz=imgsz, device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in imgs:
        model.predict(im, imgsz=imgsz, device=0, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(imgs))
    return round(elapsed_ms, 2)


def eval_on_yaml(weight_path: Path, data_yaml: Path, imgsz: int = 1280) -> Dict[str, float]:
    m = YOLO(str(weight_path))
    res = m.val(
        data=str(data_yaml),
        imgsz=imgsz,
        device=0,
        split="val",
        validator=StrideAwareSegmentationValidator,
        verbose=False,
        plots=False,
        batch=4,
    )
    out = {
        "box_p": round(float(res.box.mp), 4),
        "box_r": round(float(res.box.mr), 4),
        "box_map50": round(float(res.box.map50), 4),
        "box_map50_95": round(float(res.box.map), 4),
        "mask_p": round(float(res.seg.mp), 4),
        "mask_r": round(float(res.seg.mr), 4),
        "mask_map50": round(float(res.seg.map50), 4),
        "mask_map50_95": round(float(res.seg.map), 4),
    }
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def build_perturbed_val_datasets(tmp_root: Path) -> Dict[str, Path]:
    """Create perturbed copies of val images (with untouched labels) for automated robustness stress-tests."""
    conditions = {
        "洁净原图 (Clean)": ("none", 0.0),
        "热噪声 (Noise σ=18)": ("gaussian_noise", 0.46),
        "雾霾低对比 (Low Contrast)": ("low_contrast", 0.55),
        "航拍抖动模糊 (Motion Blur)": ("motion_blur", 0.40),
    }
    val_img_dir = DATASET_ROOT / "images" / "val"
    val_lbl_dir = DATASET_ROOT / "labels" / "val"
    yaml_map: Dict[str, Path] = {}

    for cond_name, (mode, sev) in conditions.items():
        if mode == "none":
            yaml_map[cond_name] = DATA_YAML
            continue
        c_dir = tmp_root / mode
        img_out = c_dir / "images" / "val"
        lbl_out = c_dir / "labels" / "val"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_p in sorted(val_img_dir.glob("*.jpg")):
            rgb = np.array(Image.open(img_p).convert("RGB"))
            deg = apply_robustness_perturbation(rgb, mode=mode, severity=sev)
            Image.fromarray(deg).save(img_out / img_p.name, quality=95)
            lbl_src = val_lbl_dir / f"{img_p.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, lbl_out / lbl_src.name)

        c_yaml = c_dir / "data.yaml"
        c_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(c_dir),
                    "train": "images/val",
                    "val": "images/val",
                    "nc": 1,
                    "names": {0: "hotspot"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        yaml_map[cond_name] = c_yaml

    return yaml_map


def main():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure pretrained yolo11n-seg.pt is cached cleanly inside weights/ or project root
    pretrained_pt = WEIGHTS_DIR / "yolo11n-seg.pt"
    if not pretrained_pt.exists():
        print("[1/5] Downloading pretrained yolo11n-seg.pt for backbone transfer...")
        tmp_m = YOLO("yolo11n-seg.pt")
        src_pt = Path("yolo11n-seg.pt")
        if src_pt.exists():
            shutil.move(str(src_pt), str(pretrained_pt))
        del tmp_m

    # Thermal-physics-preserving augmentation hyperparameters
    # Critically sets hsv_h=0.0 (unlike thabied/PV_Thermography's hsv_h=0.3 which corrupts Ironbow thermal physics!)
    common_train_cfg = dict(
        data=str(DATA_YAML),
        imgsz=1280,
        batch=8,
        device=0,
        workers=4,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        hsv_h=0.0,         # Preserve Ironbow temperature-to-hue mapping!
        hsv_s=0.15,
        hsv_v=0.25,
        degrees=15.0,
        translate=0.12,
        scale=0.50,
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,
        close_mosaic=25,
        copy_paste=0.20,
        overlap_mask=False,  # Keep crisp individual masks for tiny clustered hotspots!
        mask_ratio=2,        # Higher mask loss resolution for micro-hotspots!
        seed=42,
        deterministic=True,
        exist_ok=True,
        project=str(RUNS_DIR),
        plots=True,
        verbose=False,
    )

    # ----------------- Train Ablation: Vanilla YOLO11n-seg -----------------
    vanilla_dst = WEIGHTS_DIR / "yolo11n_seg_vanilla.pt"
    if not vanilla_dst.exists():
        print("\n[2/5] Training Ablation Model: Vanilla YOLO11n-seg (160 epochs, imgsz=1280)...")
        m_van = YOLO(str(pretrained_pt))
        m_van.train(name="yolo11n_seg_vanilla", epochs=160, patience=45, **common_train_cfg)
        best_van = RUNS_DIR / "yolo11n_seg_vanilla" / "weights" / "best.pt"
        shutil.copy2(best_van, vanilla_dst)
        del m_van
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"\n[2/5] Found existing {vanilla_dst}, skipping vanilla training.")

    # ----------------- Train Ours: PV-TinySeg-YOLO -----------------
    ours_dst = WEIGHTS_DIR / "pv_tinyseg_yolo.pt"
    if not ours_dst.exists():
        print("\n[3/5] Training Our Custom Model: PV-TinySeg-YOLO (P2 + ThermalCoordAtt + P5 pruned, 220 epochs, imgsz=1280)...")
        m_ours = YOLO(str(CUSTOM_YAML)).load(str(pretrained_pt))
        m_ours.train(name="pv_tinyseg_yolo", epochs=220, patience=55, **common_train_cfg)
        best_ours = RUNS_DIR / "pv_tinyseg_yolo" / "weights" / "best.pt"
        shutil.copy2(best_ours, ours_dst)
        del m_ours
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"\n[3/5] Found existing {ours_dst}, skipping custom training.")

    # ----------------- Export ONNX for Edge Deployment -----------------
    onnx_dst = WEIGHTS_DIR / "pv_tinyseg_yolo.onnx"
    print("\n[4/5] Exporting PV-TinySeg-YOLO to ONNX for edge/UAV deployment...")
    try:
        m_exp = YOLO(str(ours_dst))
        exported_path = m_exp.export(format="onnx", imgsz=1280, opset=17, simplify=False, dynamic=False)
        exported_p = Path(str(exported_path))
        if exported_p.exists() and exported_p.resolve() != onnx_dst.resolve():
            shutil.move(str(exported_p), str(onnx_dst))
        print(f"ONNX export succeeded: {onnx_dst} ({onnx_dst.stat().st_size / (1024*1024):.2f} MB)")
        del m_exp
    except Exception as exc:
        print(f"Warning: ONNX export skipped/failed: {exc}")

    # ----------------- Quantitative Benchmark & Robustness Lab -----------------
    print("\n[5/5] Running comprehensive benchmark & robustness stress-test across all 3 models...")
    val_images = sorted((DATASET_ROOT / "images" / "val").glob("*.jpg"))
    model_specs = [
        ("baseline_yolo11s", "Baseline: YOLO11s-seg (best.pt)", WEIGHTS_DIR / "baseline_yolo11s_seg.pt"),
        ("yolo11n_vanilla", "Ablation: Vanilla YOLO11n-seg", vanilla_dst),
        ("pv_tinyseg", "Ours: PV-TinySeg-YOLO (P2+CoordAtt)", ours_dst),
    ]

    model_benchmarks = []
    for key, label, wpath in model_specs:
        m = YOLO(str(wpath))
        params_m = round(sum(p.numel() for p in m.model.parameters()) / 1e6, 3)
        gflops = compute_gflops(m, imgsz=640)
        latency_ms = measure_gpu_latency_ms(m, val_images, imgsz=1280)
        del m
        gc.collect()
        torch.cuda.empty_cache()

        metrics = eval_on_yaml(wpath, DATA_YAML, imgsz=1280)
        size_mb = round(wpath.stat().st_size / (1024 * 1024), 2)
        rec = {
            "key": key,
            "label": label,
            "params_m": params_m,
            "size_mb": size_mb,
            "gflops": gflops,
            "latency_ms": latency_ms,
            "fps": round(1000.0 / max(0.1, latency_ms), 1),
            "precision": metrics["mask_p"],
            "recall": metrics["mask_r"],
            **metrics,
        }
        model_benchmarks.append(rec)
        print(
            f"  {label:38s} | Params={params_m:.2f}M | Size={size_mb:.2f}MB | GFLOPs={gflops:.1f} | "
            f"Lat={latency_ms:.1f}ms | Box mAP50={metrics['box_map50']:.4f} | Mask mAP50={metrics['mask_map50']:.4f} | "
            f"Mask mAP50-95={metrics['mask_map50_95']:.4f} | R={metrics['mask_r']:.4f}"
        )

    # Perturbed robustness benchmark
    tmp_rob = RUNS_DIR / "_tmp_robustness_val"
    if tmp_rob.exists():
        shutil.rmtree(tmp_rob)
    cond_yamls = build_perturbed_val_datasets(tmp_rob)
    robustness_results: Dict[str, Dict[str, Any]] = {}
    for cond_name, c_yaml in cond_yamls.items():
        robustness_results[cond_name] = {}
        for key, label, wpath in model_specs:
            met = eval_on_yaml(wpath, c_yaml, imgsz=1280)
            robustness_results[cond_name][label] = {
                "box_map50": met["box_map50"],
                "mask_map50": met["mask_map50"],
                "mask_r": met["mask_r"],
            }
            print(f"  [Robustness] {cond_name:24s} | {label:36s} | Mask mAP50={met['mask_map50']:.4f}")

    # Clean up temporary robustness copies
    if tmp_rob.exists():
        shutil.rmtree(tmp_rob)

    summary = {
        "dataset": {
            "name": "Topic 5 UAV Infrared PV Hotspot Segmentation (rb-seg)",
            "train_images": 88,
            "val_images": 12,
            "train_instances": 523,
            "val_instances": 99,
            "small_object_ratio_pct": 97.9,
            "ultra_tiny_ratio_pct": 62.3,
            "large_object_ratio_pct": 0.0,
            "median_size_px": [13.9, 13.9],
            "imgsz": 1280,
        },
        "models": model_benchmarks,
        "robustness": robustness_results,
    }
    out_json = RESULTS_DIR / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark summary to {out_json}")


if __name__ == "__main__":
    main()
