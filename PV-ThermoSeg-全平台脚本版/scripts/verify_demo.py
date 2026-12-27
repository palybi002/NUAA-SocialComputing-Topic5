"""End-to-end verification for PV-ThermoSeg cross-platform software (PyTorch GPU + Pure ONNX Runtime)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pv_core.inference_engine import (
    PVInferenceEngine,
    encode_image_b64,
    extract_hotspot_crops,
    render_inspection_overlay,
)
from pv_core.report_generator import build_csv_report, build_html_report, build_json_report


def main():
    sample_val = PROJECT_ROOT / "sample_images" / "val" / "DJI_20240114153003_0068_T_-_JPG.rf.d24f18e9ced229836b7b4f0f66a5ccdb.jpg"
    sample_val2 = PROJECT_ROOT / "sample_images" / "val2" / "12_jpg.rf.142bec48d4ed7fdf34be336387050304.jpg"
    assert sample_val.exists() and sample_val2.exists(), "Bundled sample_images missing!"
    img_rgb = np.array(Image.open(sample_val).convert("RGB"))
    img_val2 = np.array(Image.open(sample_val2).convert("RGB"))

    print("=== 1. Verify PyTorch + ONNX Dual-Backend Engine ===")
    engine = PVInferenceEngine(weights_dir=PROJECT_ROOT / "weights")
    models = engine.list_models()
    print("Runtime:", engine.runtime_summary())
    print("Models:", list(models.keys()))

    # Test PyTorch model if available
    if "pv_tinyseg" in models:
        r_pt = engine.predict(img_rgb, model_key="pv_tinyseg", conf=0.25, imgsz=1280)
        print(
            f"[PyTorch/Primary] {r_pt['model_name']} | {r_pt['latency_ms']} ms | "
            f"spots={r_pt['analysis']['severity_counts']} | health={r_pt['analysis']['health_score']}"
        )

    # Test Pure ONNX Runtime model explicitly
    onnx_key = "pv_tinyseg_onnx" if "pv_tinyseg_onnx" in models else "pv_tinyseg"
    r_onnx = engine.predict(img_rgb, model_key=onnx_key, conf=0.25, imgsz=1280)
    an_onnx = r_onnx["analysis"]
    print(
        f"[ONNX 1280] {r_onnx['model_name']} | {r_onnx['latency_ms']} ms | "
        f"spots={an_onnx['severity_counts']} | health={an_onnx['health_score']}"
    )
    assert an_onnx["severity_counts"]["total"] >= 10, "ONNX detection count unexpectedly low!"

    # Test ONNX SAHI-Lite on val2
    r_sahi = engine.predict(img_val2, model_key=onnx_key, conf=0.25, use_sahi=True, tile_size=480)
    print(
        f"[ONNX SAHI val2] {r_sahi['latency_ms']} ms | spots={r_sahi['analysis']['severity_counts']}"
    )

    # Save ONNX-rendered overlay for visual check
    out_dir = PROJECT_ROOT / "results" / "demo_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = render_inspection_overlay(img_rgb, an_onnx)
    Image.fromarray(vis).save(out_dir / "onnx_val_overlay.jpg", quality=92)
    crops = extract_hotspot_crops(img_rgb, an_onnx, max_crops=4)
    assert len(crops) > 0
    meta = {
        "filename": sample_val.name,
        "model_name": r_onnx["model_name"],
        "infer_mode": r_onnx["infer_mode"],
        "latency_ms": r_onnx["latency_ms"],
    }
    assert json.loads(build_json_report(an_onnx, meta))["summary"]["health_score"] == an_onnx["health_score"]
    assert "severity_level" in build_csv_report(an_onnx["hotspots"])
    assert "<html" in build_html_report(an_onnx, meta, overlay_b64=encode_image_b64(vis, quality=85))

    print("\n=== 2. Verify Streamlined FastAPI Software Endpoints ===")
    from fastapi.testclient import TestClient
    from Detect_API.endpoint import app

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "单图智能巡检诊断" in r_root.text
    assert "批量航拍巡检看板" in r_root.text
    # Ensure removed research tabs are truly gone!
    assert "模型消融对比" not in r_root.text
    assert "架构创新与数据洞察" not in r_root.text
    print("GET / (Streamlined Software UI) OK:", len(r_root.text), "bytes (ablation/architecture tabs removed!)")

    r_h = client.get("/health")
    assert r_h.status_code == 200
    print("GET /health OK:", r_h.json()["device"], "backends:", r_h.json()["backends"])

    r_s = client.get("/samples")
    assert r_s.status_code == 200 and [g["split"] for g in r_s.json()["groups"]] == ["val", "val2", "val3"]
    print("GET /samples OK (bundled sample_images):", [f"{g['split']}({len(g['files'])})" for g in r_s.json()["groups"]])

    # Test single upload
    with open(sample_val, "rb") as f:
        r_p = client.post(
            "/predict",
            files={"file": (sample_val.name, f, "image/jpeg")},
            data={"model_key": onnx_key, "conf": "0.25", "imgsz": "960"},
        )
    assert r_p.status_code == 200, r_p.text
    pb = r_p.json()
    print(f"POST /predict (file upload, ONNX 960) OK: {len(pb['predictions'])} spots, {pb['meta']['latency_ms']} ms")

    # Test multi-file batch upload (critical for Windows/Linux local usage!)
    val3_files = sorted((PROJECT_ROOT / "sample_images" / "val3").glob("*.jpg"))[:3]
    opened = [open(p, "rb") for p in val3_files]
    try:
        r_bu = client.post(
            "/predict_batch",
            files=[("files", (p.name, fh, "image/jpeg")) for p, fh in zip(val3_files, opened)],
            data={"model_key": onnx_key, "conf": "0.25", "imgsz": "640"},
        )
    finally:
        for fh in opened:
            fh.close()
    assert r_bu.status_code == 200, r_bu.text
    print("POST /predict_batch (multi-file upload) OK:", r_bu.json()["summary"])

    # Test built-in batch
    r_bb = client.post("/predict_batch", data={"split": "val3", "model_key": onnx_key, "imgsz": "640"})
    assert r_bb.status_code == 200, r_bb.text
    print("POST /predict_batch (built-in val3) OK:", r_bb.json()["summary"])

    print("\nALL CROSS-PLATFORM SOFTWARE VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
