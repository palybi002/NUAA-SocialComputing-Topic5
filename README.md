# NUAA-SocialComputing-Topic5 · 基于无人机红外巡检成像的光伏板故障检测

> **南京航空航天大学 · 社会计算应用实践班小组作业（选题 5：计算机视觉 + 智能制造）**  
> 轻量化微热斑实例分割网络 **`PV-TinySeg-YOLO (Ours)`** 与跨平台智能巡检软件 **`PV-ThermoSeg Studio`**

---

## 📦 快速获取与运行（组员协作指南）

本项目提供**两种运行版本**，以及完整的**课程报告（`.docx`）**与**课题数据集**：

| 交付内容 | 获取位置 | 适用场景与说明 |
| :--- | :--- | :--- |
| **🖥️ Windows 免安装独立软件版（`.exe`）** | 👉 前往 **[Releases 页面](https://github.com/palybi002/NUAA-SocialComputing-Topic5/releases/latest)** 下载 `PV-ThermoSeg-Windows-EXE版.zip` | 解压后直接双击 `PV-ThermoSeg.exe` 即可启动（内置 Win64 运行时、VC++ 库与 3 个 ONNX 模型，**无需安装 Python**） |
| **💻 全平台脚本源码版（Windows / Linux / macOS）** | 仓库目录 [`PV-ThermoSeg-全平台脚本版/`](./PV-ThermoSeg-全平台脚本版/) | 支持组员阅读/修改前后端源码、复现训练消融实验，或调用 NVIDIA CUDA GPU 极速推理 |
| **📄 课程报告（Word 可编辑版，正文 1.5 万+ 字）** | [`选题5_基于无人机红外巡检成像的光伏板故障检测_课程报告.docx`](./选题5_基于无人机红外巡检成像的光伏板故障检测_课程报告.docx) | 已套用南航官方封面模板，含 6 张 300 DPI 学术图表与 6 张三线表；组员可直接下载填写学号、姓名与贡献度 |
| **📘 软件详细使用说明** | [`使用说明.md`](./使用说明.md) | 双版本启动方法、界面交互功能（卷帘对比、微热斑局部放大、航次批巡检、工单导出）详解 |
| **🗂️ 原始课题数据集** | [`课题5数据集.zip`](./课题5数据集.zip) | 选题 5 无人机红外热成像光伏数据集（`rb-seg` COCO/YOLO 实例分割标注 + 跨视角测试集） |

---

## 🚀 全平台脚本版快速启动

克隆本仓库后，无需下载数 GB 的深度学习重依赖即可直接运行轻量 ONNX 引擎：

```bash
git clone https://github.com/palybi002/NUAA-SocialComputing-Topic5.git
cd NUAA-SocialComputing-Topic5/PV-ThermoSeg-全平台脚本版
```

- **Windows 系统**：直接双击 `start_windows.bat`
- **Linux / macOS 系统**：
  ```bash
  ./start_linux.sh
  ```
  > 若在远程无桌面 Linux 服务器运行，可执行：`./start_linux.sh --host 0.0.0.0 --port 8000 --no-browser`

---

## ✨ 本文模型 `PV-TinySeg-YOLO (Ours)` 核心创新与实测指标

针对真实电站无人机航拍红外数据集中 **97.9% 为 `<32×32 px` 小目标、59.6% 为 `<16×16 px` 极微目标、0.0% 为 `≥64×64 px` 大目标** 的分布特征，本文设计了与常规复现明显区分的 **`PV-TinySeg-YOLO`**：

1. **新增 `P2/4` 高分辨微热斑分割支路**：将掩码原型（Proto）空间分辨率由 `320×320` 提升至 `640×640`（采样密度提升 **4×**）；
2. **剪除冗余 `P5/32` 大目标分支**：消除零大目标场景下占总参数逾 60% 的深层冗余通道；
3. **自研 `ThermalCoordAtt` 注意力模块**：融合光伏组件正交网格双路（Mean + Max）坐标池化与 $3\times 3$ 局部热高通对比残差，全算子原生兼容动态 ONNX；
4. **热力学色彩保真增强策略（`hsv_h = 0.0`）** 与 **步长感知分割验证器（`StrideAwareSegmentationValidator`）**。

| 模型对比 (`1280×1280`) | 参数量 | 权重体积 (`.pt` / `.onnx`) | 计算量 | Box mAP@0.5 | Mask mAP@0.5 | Mask Recall (召回率) | 低对比度雾霾 Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO11s-seg` (数据集原始基线) | 10.08M | 19.74 MB / 38.50 MB | 33.19 GFLOPs | 83.16% | 81.21% | 71.72% | 56.57% |
| `YOLO11n-seg` (轻量化对照基线) | 2.86M | 5.93 MB / 10.97 MB | 9.85 GFLOPs | 82.87% | 82.82% | 77.54% | 72.73% |
| **`PV-TinySeg-YOLO (Ours)`** | **2.07M (-79.5%)** | **5.05 MB / 7.97 MB** | **14.28 GFLOPs** | **83.57%** | **82.92%** | **85.98% (+14.26%)** | **79.80% (+23.23%)** |

---

## 🤝 小组成员协同修改流程

1. **查看与运行**：组员可直接克隆仓库运行脚本版，或在 **Releases** 下载 `PV-ThermoSeg-Windows-EXE版.zip` 在 Windows 电脑双击演示。
2. **添加组员编辑权限（Collaborators）**：仓库创建者在 GitHub 仓库页面点击 **`Settings` → `Collaborators` → `Add people`**，输入组员的 GitHub 用户名邀请加入后，组员即可直接 `git push` 提交代码与更新报告。
3. **日常同步与提交**：
   ```bash
   git pull origin main
   # 修改代码或更新课程报告 .docx 后：
   git add .
   git commit -m "Update report / demo"
   git push origin main
   ```
