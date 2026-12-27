# PV-ThermoSeg Studio · 光伏无人机红外智能巡检系统（全平台脚本版）

本目录为跨平台脚本与源码版本（支持 Windows / Linux / macOS，自动适配 NVIDIA GPU 加速或 ONNX 轻量 CPU 引擎，内置全部 **3 个对比模型** 与 **26 张真实无人机红外测试样本**）。

- **完整启动与界面使用说明**：请查阅同级目录下的 **[`../使用说明.md`](../使用说明.md)**。
- **Linux / macOS 一键启动**：`./start_linux.sh`（远程无界面服务器：`./start_linux.sh --host 0.0.0.0 --port 8000 --no-browser`）
- **Windows 一键启动**：双击 `start_windows.bat`（或直接使用同级目录免 Python 的 `PV-ThermoSeg-Windows-EXE版/PV-ThermoSeg.exe`）。
- **实验评测数据（供报告参考）**：见 [`results/benchmark_summary.json`](results/benchmark_summary.json)。
