# 环境与模型

## 基础环境

项目支持 Python 3.10–3.12。最终用户首次安装建议使用项目根目录的 `install.bat`（Windows）或 `install.sh`（Linux/macOS）：脚本会创建虚拟环境、安装经过测试的 CPU/CUDA 依赖组合、运行 `pip check`，并在 Windows 桌面创建快捷方式。

Windows 自动选择配置：

```bat
install.bat --profile auto
```

也可以明确指定：

```bat
install.bat --profile cpu
install.bat --profile cuda
```

源码开发者可以手动安装。先选择与硬件匹配的锁定文件，再以 `--no-deps` 安装本项目，避免解析器重新替换已验证的版本：

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
python -m pip install -r requirements-lock-cpu.txt
python -m pip install --no-deps -e .
```

NVIDIA CUDA 12.1 用户将第一条依赖命令替换为 `requirements-lock-cuda-cu121.txt`。CPU 环境可以运行应用，但训练和实时推理速度会较慢。

## GPU 与 PyTorch

GPU 用户应先确认驱动与 PyTorch 组合可用：

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

`nvidia-smi` 显示的 CUDA 版本代表驱动支持能力，不等同于本机一定安装了相同版本的 CUDA Toolkit。以项目安装脚本和 PyTorch 官方安装页给出的兼容组合为准；当前发布安装器固定使用 CUDA 12.1 wheel。

## 可选组件

| 组件 | 安装方式 | 用途 |
| --- | --- | --- |
| SAM2 | `python -m pip install -e ".[sam]"` | 交互式分割和 YOLO+SAM2 批量标注 |
| Grounding DINO | `python -m pip install -e ".[dino]"` | 文本提示词零样本检测 |
| Intel RealSense | `python -m pip install -e ".[realsense]"` | Intel 深度相机 |
| TensorRT | `python -m pip install -e ".[tensorrt]"` | NVIDIA 高性能推理与 engine 导出 |

安装器也支持在创建环境时传入 `--with-sam`、`--with-dino`、`--with-realsense` 和 `--with-tensorrt`。可选组件按需安装；不要把 `onnxruntime` 与 `onnxruntime-gpu` 同时装入同一个环境。

## 模型位置

应用首次运行会创建模型目录：

```text
system_model/
├── yolo/              # YOLO 预训练模型
├── sam2/              # SAM2 权重
├── grounding_dino/    # Grounding DINO 权重
└── user_trained/      # 用户训练模型
```

YOLO 预训练权重通常会在第一次使用时自动下载。SAM2 与 Grounding DINO 权重可通过界面下载或手动放入对应目录。

模型下载会校验受信任来源和 SHA256；校验失败的临时文件会被移除，不会替换已有模型。

## TensorRT 安装与检查

安装完成后可验证 Python 绑定：

```bash
python -c "import tensorrt as trt; print(trt.__version__)"
```

若出现 `No module named 'tensorrt'`，请确认安装命令使用的是运行应用的同一个虚拟环境。若导出阶段报版本不兼容，请记录 TensorRT、CUDA、PyTorch、Ultralytics 与 GPU 型号后再查询[诊断与排障](troubleshooting.md)。

便携版 Windows ZIP 不支持在解压后的目录中通过 `pip install` 追加可选组件；需要这些组件时请改用源码安装器，或构建包含该组件的专用版本。
