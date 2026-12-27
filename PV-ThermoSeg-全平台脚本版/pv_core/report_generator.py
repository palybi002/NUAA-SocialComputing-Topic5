"""Inspection work-order report generator (JSON, CSV, and printable HTML)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from typing import Any, Dict, List


def build_json_report(analysis: Dict[str, Any], meta: Dict[str, Any]) -> str:
    payload = {
        "report_generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "system": "PV-ThermoSeg-Lite (UAV Infrared PV Hotspot Inspection)",
        "meta": meta,
        "summary": {k: v for k, v in analysis.items() if k != "hotspots"},
        "hotspots": analysis.get("hotspots", []),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_csv_report(hotspots: List[Dict[str, Any]], source_name: str = "") -> str:
    buf = io.StringIO()
    fields = [
        "source",
        "id",
        "severity_level",
        "fault_pattern",
        "confidence",
        "area_px",
        "est_peak_temp_c",
        "est_delta_temp_c",
        "thermal_zscore",
        "bbox",
        "maintenance_advice",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for h in hotspots:
        writer.writerow(
            {
                "source": h.get("source", source_name),
                "id": h["id"],
                "severity_level": h["severity_level"],
                "fault_pattern": h["fault_pattern"],
                "confidence": h["confidence"],
                "area_px": h["area_px"],
                "est_peak_temp_c": h["est_peak_temp_c"],
                "est_delta_temp_c": h["est_delta_temp_c"],
                "thermal_zscore": h["thermal_zscore"],
                "bbox": str(h["bbox"]),
                "maintenance_advice": h["maintenance_advice"],
            }
        )
    return buf.getvalue()


def build_html_report(analysis: Dict[str, Any], meta: Dict[str, Any], overlay_b64: str = "") -> str:
    counts = analysis["severity_counts"]
    rows_html = []
    for h in analysis.get("hotspots", []):
        badge_color = {"L3": "#e53935", "L2": "#fb8c00", "L1": "#fdd835"}.get(h["severity_code"], "#90a4ae")
        text_color = "#fff" if h["severity_code"] != "L1" else "#222"
        rows_html.append(
            f"""
            <tr>
              <td>#{h['id']}</td>
              <td><span style="background:{badge_color};color:{text_color};padding:2px 8px;border-radius:10px;font-weight:600;">{h['severity_level']}</span></td>
              <td>{h['fault_pattern']}</td>
              <td>{h['confidence']:.2f}</td>
              <td>{h['area_px']} px²</td>
              <td>{h['est_peak_temp_c']} °C</td>
              <td>+{h['est_delta_temp_c']} °C (Z={h['thermal_zscore']})</td>
              <td>{h['maintenance_advice']}</td>
            </tr>
            """
        )

    table_body = (
        "".join(rows_html)
        if rows_html
        else '<tr><td colspan="8" style="text-align:center;color:#2e7d32;">未检出明显热斑异常，光伏组件温度分布均匀。</td></tr>'
    )
    img_block = (
        f'<div style="text-align:center;margin:16px 0;"><img src="data:image/jpeg;base64,{overlay_b64}" style="max-width:100%;max-height:520px;border-radius:8px;border:1px solid #ddd;"/></div>'
        if overlay_b64
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>光伏无人机红外巡检诊断报告 - PV-ThermoSeg-Lite</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 28px; color: #1f2937; background: #f9fafb; }}
  .card {{ background: #fff; border-radius: 12px; padding: 22px 26px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); margin-bottom: 18px; }}
  h1 {{ margin: 0 0 6px 0; color: #0f172a; font-size: 22px; }}
  .sub {{ color: #64748b; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-top: 14px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; text-align: center; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
  .kpi .k {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: 9px 8px; text-align: left; }}
  th {{ background: #f1f5f9; color: #334155; }}
</style>
</head>
<body>
  <div class="card">
    <h1>无人机光伏红外巡检故障诊断报告</h1>
    <div class="sub">
      系统：PV-ThermoSeg-Lite | 样本：{meta.get('filename', 'N/A')} | 模型：{meta.get('model_name', 'N/A')} |
      推理模式：{meta.get('infer_mode', 'N/A')} | 耗时：{meta.get('latency_ms', 0):.1f} ms |
      生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    </div>
    <div class="kpis">
      <div class="kpi"><div class="v">{analysis['health_score']}</div><div class="k">光伏区健康评分</div></div>
      <div class="kpi"><div class="v">{counts['total']}</div><div class="k">检出热斑总数</div></div>
      <div class="kpi"><div class="v" style="color:#e53935;">{counts['L3']}</div><div class="k">L3 高危热斑</div></div>
      <div class="kpi"><div class="v" style="color:#fb8c00;">{counts['L2']}</div><div class="k">L2 中危热斑</div></div>
      <div class="kpi"><div class="v">+{analysis['max_est_delta_temp_c']} °C</div><div class="k">最大相对温升(估)</div></div>
    </div>
  </div>
  <div class="card">
    <h3>热成像实例分割与定位结果</h3>
    {img_block}
  </div>
  <div class="card">
    <h3>热斑故障明细与运维建议</h3>
    <p class="sub">注：相对温度估算基于铁红(Ironbow)伪彩映射与标定温区 [{analysis['calibration_temp_range_c'][0]}°C, {analysis['calibration_temp_range_c'][1]}°C]，结合局部组件背景环对比度进行 IEC TS 62446-3 风格分级。</p>
    <table>
      <thead>
        <tr>
          <th>编号</th><th>告警等级</th><th>异常模式</th><th>置信度</th>
          <th>掩码面积</th><th>峰值估算温度</th><th>局部相对温升</th><th>运维建议</th>
        </tr>
      </thead>
      <tbody>{table_body}</tbody>
    </table>
  </div>
</body>
</html>"""
