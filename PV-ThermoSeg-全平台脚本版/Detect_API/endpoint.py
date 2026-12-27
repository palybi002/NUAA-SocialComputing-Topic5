"""
PV-ThermoSeg-Lite Cross-Platform FastAPI Application Backend (Windows & Linux).
Serves the interactive PV Infrared Inspection Software UI & REST endpoints cleanly
without any hardcoded OS paths or heavy frontend dependencies.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image

PROJECT_ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pv_core.inference_engine import (
    PVInferenceEngine,
    encode_image_b64,
    extract_hotspot_crops,
    render_inspection_overlay,
)
from pv_core.report_generator import build_csv_report, build_html_report, build_json_report

ALLOWED_SPLITS = ("val", "val2", "val3")


def _resolve_samples_dir() -> Path:
    bundled = PROJECT_ROOT / "sample_images"
    if bundled.exists():
        return bundled
    env_dir = os.environ.get("PV_SAMPLES_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    return bundled


SAMPLES_DIR = _resolve_samples_dir()

app = FastAPI(
    title="光伏无人机红外巡检智能诊断软件",
    description="PV-ThermoSeg-Lite Cross-Platform UAV Infrared PV Hotspot Inspection Software",
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = PVInferenceEngine(
    weights_dir=PROJECT_ROOT / "weights",
    device=os.environ.get("PV_DEVICE") or None,
)


def _resolve_sample_path(split: str, filename: str) -> Path:
    if split not in ALLOWED_SPLITS:
        raise HTTPException(status_code=400, detail=f"Invalid split: {split}")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (SAMPLES_DIR / split / filename).resolve()
    base = (SAMPLES_DIR / split).resolve()
    if not str(path).startswith(str(base)) or not path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return path


async def _load_input_image(
    file: Optional[UploadFile],
    sample_split: Optional[str],
    sample_name: Optional[str],
) -> tuple[str, np.ndarray]:
    if file is not None and file.filename:
        contents = await file.read()
        try:
            img = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法解析图像文件: {exc}") from exc
        return file.filename, np.array(img)
    if sample_split and sample_name:
        p = _resolve_sample_path(sample_split, sample_name)
        return p.name, np.array(Image.open(p).convert("RGB"))
    raise HTTPException(status_code=400, detail="请上传红外图像或选择内置巡检样本。")


@app.get("/", response_class=HTMLResponse)
def serve_web_app():
    html_path = PROJECT_ROOT / "Web_App" / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>PV-ThermoSeg-Lite</h1><p>UI file missing. Visit /docs for API.</p>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    rt = engine.runtime_summary()
    return {
        "status": "ok",
        **rt,
        "models": engine.list_models(),
    }


@app.get("/models")
def list_models():
    return {"models": engine.list_models()}


@app.get("/samples")
def list_samples():
    labels = {
        "val": "标准无人机巡检样本 (1280×1280)",
        "val2": "跨高度多视角巡检样本",
        "val3": "低空局部特写样本",
    }
    groups = []
    for sp in ALLOWED_SPLITS:
        d = SAMPLES_DIR / sp
        if d.exists():
            imgs = sorted(p.name for p in d.glob("*.jpg")) + sorted(p.name for p in d.glob("*.png"))
            if imgs:
                groups.append({"split": sp, "label": labels[sp], "files": imgs})
    return {"groups": groups}


@app.get("/sample-image/{split}/{filename}")
def get_sample_image(split: str, filename: str):
    return FileResponse(_resolve_sample_path(split, filename), media_type="image/jpeg")


@app.post("/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    sample_split: Optional[str] = Form(None),
    sample_name: Optional[str] = Form(None),
    model_key: str = Form("pv_tinyseg"),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int = Form(1280),
    use_sahi: bool = Form(False),
    tile_size: int = Form(640),
    overlap: float = Form(0.25),
    use_clahe: bool = Form(False),
    t_min_c: float = Form(20.0),
    t_max_c: float = Form(85.0),
    show_masks: bool = Form(True),
    show_boxes: bool = Form(True),
    show_labels: bool = Form(True),
    return_overlay: bool = Form(True),
    return_crops: bool = Form(True),
):
    filename, img_rgb = await _load_input_image(file, sample_split, sample_name)
    out = engine.predict(
        image_rgb=img_rgb,
        model_key=model_key,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        use_sahi=use_sahi,
        tile_size=tile_size,
        overlap=overlap,
        use_clahe=use_clahe,
        t_min_c=t_min_c,
        t_max_c=t_max_c,
    )
    analysis = out["analysis"]

    overlay_b64 = None
    original_b64 = None
    if return_overlay:
        vis = render_inspection_overlay(
            img_rgb, analysis, show_masks=show_masks, show_boxes=show_boxes, show_labels=show_labels
        )
        overlay_b64 = encode_image_b64(vis, quality=88)
        original_b64 = encode_image_b64(img_rgb, quality=85)

    crops_payload = []
    if return_crops and analysis["hotspots"]:
        for item in extract_hotspot_crops(img_rgb, analysis, pad=36, out_size=184, max_crops=20):
            crops_payload.append(
                {
                    "id": item["spot"]["id"],
                    "severity_code": item["spot"]["severity_code"],
                    "severity_level": item["spot"]["severity_level"],
                    "fault_pattern": item["spot"]["fault_pattern"],
                    "est_peak_temp_c": item["spot"]["est_peak_temp_c"],
                    "est_delta_temp_c": item["spot"]["est_delta_temp_c"],
                    "thermal_zscore": item["spot"]["thermal_zscore"],
                    "area_px": item["spot"]["area_px"],
                    "maintenance_advice": item["spot"]["maintenance_advice"],
                    "confidence": item["spot"]["confidence"],
                    "image_b64": encode_image_b64(item["image"], quality=90),
                }
            )

    meta = {
        "filename": filename,
        "model_key": out["model_key"],
        "model_name": out["model_name"],
        "model_size_mb": out["model_size_mb"],
        "backend": out["backend"],
        "infer_mode": out["infer_mode"],
        "use_clahe": out["use_clahe"],
        "latency_ms": out["latency_ms"],
    }

    predictions = [
        {
            "id": h["id"],
            "box": h["bbox"],
            "confidence": h["confidence"],
            "class": 0,
            "class_name": h["class_name"],
            "severity_code": h["severity_code"],
            "severity_level": h["severity_level"],
            "fault_pattern": h["fault_pattern"],
            "area_px": h["area_px"],
            "est_peak_temp_c": h["est_peak_temp_c"],
            "est_delta_temp_c": h["est_delta_temp_c"],
            "thermal_zscore": h["thermal_zscore"],
            "polygon": h["polygon"],
            "maintenance_advice": h["maintenance_advice"],
        }
        for h in analysis["hotspots"]
    ]

    return {
        "meta": meta,
        "predictions": predictions,
        "analysis": analysis,
        "original_b64": original_b64,
        "overlay_b64": overlay_b64,
        "crops": crops_payload,
        "reports": {
            "csv": build_csv_report(analysis["hotspots"], source_name=filename),
            "json": build_json_report(analysis, meta),
            "html": build_html_report(analysis, meta, overlay_b64=overlay_b64 or ""),
        },
    }


@app.post("/predict_batch")
async def predict_batch(
    files: Optional[List[UploadFile]] = File(None),
    split: Optional[str] = Form(None),
    model_key: str = Form("pv_tinyseg"),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int = Form(1280),
    use_sahi: bool = Form(False),
    use_clahe: bool = Form(False),
    t_min_c: float = Form(20.0),
    t_max_c: float = Form(85.0),
    max_images: int = Form(24),
):
    items: List[tuple[str, np.ndarray]] = []
    source_label = "本地批量上传"

    if files and any(f.filename for f in files):
        for f in files[: max(1, min(int(max_images), 50))]:
            if not f.filename:
                continue
            raw = await f.read()
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                items.append((f.filename, np.array(img)))
            except Exception:
                continue
    elif split:
        if split not in ALLOWED_SPLITS:
            raise HTTPException(status_code=400, detail="Invalid split")
        img_dir = SAMPLES_DIR / split
        paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        for fp in paths[: max(1, min(int(max_images), 50))]:
            items.append((fp.name, np.array(Image.open(fp).convert("RGB"))))
        source_label = f"内置巡检批次 ({split})"

    if not items:
        raise HTTPException(status_code=400, detail="请上传至少一张本地红外图像或选择内置巡检批次。")

    frames = []
    all_spots = []
    gallery_candidates = []
    totals = {"total": 0, "L3": 0, "L2": 0, "L1": 0}
    latencies = []
    health_scores = []

    for fname, rgb in items:
        out = engine.predict(
            image_rgb=rgb,
            model_key=model_key,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            use_sahi=use_sahi,
            use_clahe=use_clahe,
            t_min_c=t_min_c,
            t_max_c=t_max_c,
        )
        an = out["analysis"]
        sc = an["severity_counts"]
        for k in totals:
            totals[k] += sc[k]
        latencies.append(out["latency_ms"])
        health_scores.append(an["health_score"])
        frames.append(
            {
                "filename": fname,
                "health_score": an["health_score"],
                "station_status": an["station_status"],
                "total": sc["total"],
                "L3": sc["L3"],
                "L2": sc["L2"],
                "L1": sc["L1"],
                "max_delta_c": an["max_est_delta_temp_c"],
                "latency_ms": out["latency_ms"],
            }
        )
        for h in an["hotspots"]:
            all_spots.append({**h, "source": fname})
        if sc["total"] > 0:
            vis = render_inspection_overlay(rgb, an)
            pil_v = Image.fromarray(vis)
            pil_v.thumbnail((640, 640))
            gallery_candidates.append(
                {
                    "health_score": an["health_score"],
                    "filename": fname,
                    "split": split or "",
                    "total": sc["total"],
                    "L3": sc["L3"],
                    "L2": sc["L2"],
                    "L1": sc["L1"],
                    "max_delta_c": an["max_est_delta_temp_c"],
                    "thumb_b64": encode_image_b64(np.array(pil_v), quality=84),
                }
            )

    gallery_candidates.sort(key=lambda x: (x["health_score"], -x["total"]))
    abnormal_frames = sum(1 for f in frames if f["total"] > 0)
    avg_lat = round(float(np.mean(latencies)), 2) if latencies else 0.0

    return {
        "source_label": source_label,
        "summary": {
            "total_frames": len(frames),
            "abnormal_frames": abnormal_frames,
            "abnormal_rate_pct": round(100.0 * abnormal_frames / max(1, len(frames)), 1),
            "avg_health_score": round(float(np.mean(health_scores)), 1) if health_scores else 100.0,
            "avg_latency_ms": avg_lat,
            "fps": round(1000.0 / max(0.1, avg_lat), 1),
            "severity_counts": totals,
        },
        "frames": frames,
        "top_risk_gallery": gallery_candidates[:6],
        "csv_report": build_csv_report(all_spots),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
