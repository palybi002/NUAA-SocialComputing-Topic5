# 基于无人机红外巡检成像的光伏板故障检测 · PV-ThermoSeg Studio

> **轻量化微热斑实例分割网络 `PV-TinySeg-YOLO (Ours)` 与跨平台智能巡检诊断系统**

本项目面向无人机光伏电站红外热成像自动化巡检场景，针对航拍热斑目标尺寸极小、金属支架热反射干扰及边缘端低资源部署需求，设计了轻量化微热斑实例分割模型 **`PV-TinySeg-YOLO`**，并配套构建了集实例分割、局部相对温升（$\Delta T$）热力学分级与运维工单导出于一体的跨平台巡检软件 **`PV-ThermoSeg Studio`**。

---

## 📂 仓库目录与交付清单

| 目录 / 文件 | 说明 |
| :--- | :--- |
| **[Releases · `PV-ThermoSeg-Windows-EXE.zip`](https://github.com/palybi002/NUAA-SocialComputing-Topic5/releases/latest)** | **Windows 64 位免环境独立软件版**（解压后直接双击 `PV-ThermoSeg.exe` 启动，内置运行时与全部 3 个 ONNX 模型，无需安装 Python） |
| [`PV-ThermoSeg-全平台脚本版/`](./PV-ThermoSeg-全平台脚本版/) | **跨平台脚本与源码版**（支持 Windows / Linux / macOS，支持 CPU 轻量 ONNX 推理与 NVIDIA CUDA GPU 加速） |
| [`dataset/rb-seg/`](./dataset/rb-seg/) | **无人机光伏红外热成像数据集**（含 `train` / `val` 实例分割多边形标注及 `val2` / `val3` 跨高度多视角巡检图像） |
| [`选题5_基于无人机红外巡检成像的光伏板故障检测_课程报告.docx`](./选题5_基于无人机红外巡检成像的光伏板故障检测_课程报告.docx) | **项目研究与实验报告（Word 版）**（含模型架构设计、消融实验、鲁棒性评估及系统工程实现） |
| [`使用说明.md`](./使用说明.md) | **软件详细使用说明**（双版本启动方式、交互检视功能与常见问题说明） |

---

## 🚀 快速启动

### 方式一：Windows 独立可执行版（免安装环境）
前往 **[Releases 页面](https://github.com/palybi002/NUAA-SocialComputing-Topic5/releases/latest)** 下载 `PV-ThermoSeg-Windows-EXE.zip`，完整解压后双击 **`PV-ThermoSeg.exe`** 即可运行。

### 方式二：全平台脚本版（Windows / Linux / macOS）

```bash
git clone https://github.com/palybi002/NUAA-SocialComputing-Topic5.git
cd NUAA-SocialComputing-Topic5/PV-ThermoSeg-全平台脚本版
```

- **Windows**：双击 `start_windows.bat`
- **Linux / macOS**：
  ```bash
  ./start_linux.sh
  ```
  > 无桌面远程服务器模式：`./start_linux.sh --host 0.0.0.0 --port 8000 --no-browser`

---

## ✨ 模型设计 `PV-TinySeg-YOLO (Ours)` 与性能对比

对真实电站无人机航拍红外数据集 [`dataset/rb-seg`](./dataset/rb-seg/)（`1280×1280` 分辨率，共 622 个热斑多边形实例）的统计表明：**97.9%** 的热斑属于 `<32×32 px` 小目标，其中 **59.6%** 属于 `<16×16 px` 极微目标，且 `≥64×64 px` 大目标占比为 **0.0%**。围绕该先验特征，`PV-TinySeg-YOLO` 进行了针对性架构重构：

1. **新增 `P2/4` 高分辨微热斑分割支路**：将掩码原型（Proto）空间分辨率由 `320×320` 提升至 `640×640`（空间采样密度提升 **4×**）；
2. **剪除冗余 `P5/32` 大目标分支**：移除零大目标场景下占总参数逾 60% 的深层冗余通道；
3. **`ThermalCoordAtt` 光伏网格双路坐标与局部热对比注意力**：融合正交方向 `Mean + Max` 双路坐标池化与 $3\times 3$ 局部热高通对比残差，全算子原生兼容动态 ONNX；
4. **热力学色彩保真增强策略（`hsv_h = 0.0`）** 与 **步长感知分割验证器（`StrideAwareSegmentationValidator`）**。

| 模型 (`1280×1280`) | 参数量 | 权重体积 (`.pt` / `.onnx`) | 计算量 | Box mAP@0.5 | Mask mAP@0.5 | Mask Recall | 低对比度退化 Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO11s-seg` (传统基线) | 10.08M | 19.74 MB / 38.50 MB | 33.19 GFLOPs | 83.16% | 81.21% | 71.72% | 56.57% |
| `YOLO11n-seg` (轻量基线) | 2.86M | 5.93 MB / 10.97 MB | 9.85 GFLOPs | 82.87% | 82.82% | 77.54% | 72.73% |
| **`PV-TinySeg-YOLO (Ours)`** | **2.07M (-79.5%)** | **5.05 MB / 7.97 MB** | **14.28 GFLOPs** | **83.57%** | **82.92%** | **85.98% (+14.26%)** | **79.80% (+23.23%)** |

---

## 🗂️ 数据集目录结构（`dataset/rb-seg`）

```text
dataset/rb-seg/
├── images/
│   ├── train/          # 训练集红外航拍图像（88 张，1280×1280）
│   ├── val/            # 验证集红外航拍图像（12 张，1280×1280）
│   ├── val2/           # 跨高度多视角巡检测试集（10 张）
│   └── val3/           # 低空组件近景特写测试集（4 张）
├── labels/
│   ├── train/          # 训练集实例分割多边形标注（523 个热斑实例）
│   └── val/            # 验证集实例分割多边形标注（99 个热斑实例）
└── best.pt             # 数据集附带原始 YOLO11s-seg 基线权重
```
