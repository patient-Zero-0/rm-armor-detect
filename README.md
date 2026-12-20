# RoboMaster 装甲板识别 (rm-armor-detect)

> YOLOv8n 装甲板检测 + 多帧跟踪 + PnP 3D 位姿 —— 支持**摄像头**（内置/外接）和**图片**输入。

![mAP50](https://img.shields.io/badge/mAP50-0.932-brightgreen)
![mAP50-95](https://img.shields.io/badge/mAP50--95-0.793-green)
![fps](https://img.shields.io/badge/CPU-18.9%20fps-blue)
![trt](https://img.shields.io/badge/TensorRT-192.9%20fps-orange)

---

## ✨ 特性

- 🎯 **6 类装甲板识别**　red1/red2/red3 + blue1/blue2/blue3
- 🎥 **摄像头/图片/视频**　一行命令搞定，内置或外接摄像头都行
- 🔁 **多帧跟踪**　IoU 贪心关联 + 中值平滑，抗遮挡/灯条闪烁
- 📐 **PnP 3D 位姿**　距离(米) + yaw/pitch/roll，用 RM 官方装甲尺寸
- ⚡ **轻量部署**　只依赖 onnxruntime + opencv，无 torch/ultralytics
- 🚀 **TensorRT 加速**　可选，T4 上 192.9 fps
- 🧱 **C++17 核心 + Python 绑定**　一份实现两个入口（pybind11 扩展 / C++ CLI）
- 🖥 **跨设备友好**　Arch / Ubuntu / Fedora / macOS 安装命令都写在下文


## 📊 模型性能

| 指标 | 值 |
|------|-----|
| 模型 | YOLOv8n |
| **mAP50** | **0.932** |
| **mAP50-95** | **0.793** |
| Precision | 0.892 |
| Recall | 0.885 |

每类 AP50: blue3 0.983 · red3 0.946 · blue1 0.944 · red1 0.926 · blue2 0.905 · red2 0.887

**速度实测：**

| 方式 | 延迟 | 帧率 |
|------|------|------|
| ONNX Runtime (CPU, 本机 i5) | 53–56 ms | 17.9–18.9 fps |
| ONNX Runtime (CPU, T4机器) | 56 ms | 17.9 fps |
| **TensorRT engine (T4)** | **5.18 ms** | **192.9 fps** |

## 📁 项目结构

**C++17 核心 + Python 绑定**：检测/跟踪/PnP 只有**一份实现**（`cpp/src/`），
Python 通过 pybind11 扩展 `_armor_native` 直接调用它。

```
rm-armor-detect/
├── detect.py               ← [Python] 主入口: 摄像头 / 图片 / 视频
├── armor_detector.py        ← [Python] 薄封装: import _armor_native 调 C++ 核心
├── pnp_pose.py             ← [Python] 纯 Python PnP (仅扩展缺失时回退用)
├── requirements.txt
├── build_bin.sh            ← PyInstaller 打包脚本 (生成单文件可执行)
├── cpp/                    ← ★ 核心实现 (C++17)
│   ├── CMakeLists.txt       ← 同时产出 C++ CLI 和 Python 扩展
│   └── src/
│       ├── main.cpp            ← C++ CLI 入口 (摄像头 / 图片 / 视频)
│       ├── bindings.cpp        ← pybind11 绑定: 暴露给 Python
│       ├── armor_detector.*    ← 检测 + 跟踪 + PnP 整合
│       ├── yolo_onnx.*         ← ONNX Runtime C++ 推理 (letterbox + NMS)
│       ├── tracker.*           ← IoU 贪心跟踪 + 中值平滑
│       └── pnp_pose.*          ← solvePnP 姿态解算
├── models/
│   ├── best.onnx         ← 12.7MB, 通用 (任意平台)
│   └── best.engine       ← 87.5MB, TensorRT / Tesla T4 (可选)
└── README.md
```

### 架构: C++ 核心 + Python 绑定

```
  detect.py ──┐
              ├── import _armor_native (pybind11 扩展 .so)
  armor_detector.py ─┘         │
                              ▼
                 cpp/src/  C++17 核心 (唯一实现)
                 yolo_onnx → tracker → pnp_pose
                              │
                     ┌────────┴────────┐
                 Python 调用          C++ CLI (cpp/build/rm_armor_detect)
```

- **一份核心**：推理、NMS、IoU 跟踪、PnP 全在 `cpp/src/`，Python 不再重复实现
- **Python 是薄封装**：`armor_detector.py` 只做 numpy ↔ C++ 的数据转换 + 画框
- **两条入口**：Python 脚本（好上手）和 C++ CLI（板载部署）
- 若 `_armor_native` 没编译出来，Python 会自动回退到纯 Python 回退实现
  （结果一致，只是慢一些）

### 速度

| 方式 | 延迟 | 帧率 |
|------|------|------|
| Python → C++ 扩展 (ONNX CPU) | 51–54 ms | 18.5–19.6 fps |
| C++ CLI (ONNX CPU) | 40–42 ms | 24 fps |
| C++ CLI (TensorRT T4) | 5.18 ms | 192.9 fps |

## 🔧 环境配置

> 本机验证过的版本（Arch Linux，2026-12）：g++ 16.2 / CMake 4.5 / OpenCV 5.1 /
> ONNX Runtime 1.32 / Python 3.12 / pybind11 3.1。其他版本也能用，见下表。

### 依赖一览

| 依赖 | 最低 | 说明 |
|------|------|------|
| **Python 3.9+** | 3.9 | 跑 `detect.py` / 扩展绑定 |
| **g++ / clang++** | 支持 C++17 | 编译 C++ 核心 |
| **CMake** | 3.16 | 构建 |
| **OpenCV (C++)** | 4.5 | 4.x 或 5.x 都行（见下方差异说明）|
| **ONNX Runtime (C++)** | 1.16 | 头文件 + `.so` 都要 |
| **pybind11** | 2.10 | 只为 Python 扩展（C++ CLI 不需要）|
| **Python3-dev** | — | `Python.h`，编扩展要用 |
| **onnxruntime** (pip) | 1.16 | Python 侧推理 |
| **numpy** (pip) | 1.24 | |
| **opencv-python** (pip) | 4.8 | 无桌面环境用 `opencv-python-headless` |

### 1. Python 依赖

```bash
python3 -m venv .venv && source .venv/bin/activate   # 建议用虚拟环境
pip install -r requirements.txt
```

`requirements.txt` 内容：`onnxruntime>=1.16` / `numpy>=1.24` / `opencv-python>=4.8`

> ⚠️ 无桌面的服务器/机器人上，把 `opencv-python` 换成 `opencv-python-headless`
> （没有 GUI 支持，但检测/存盘照常）。装了 headless 就不用在代码里判断了。

### 2. 系统依赖（C++ 核心）

**Arch Linux / EndeavourOS**

```bash
sudo pacman -S --needed gcc cmake opencv onnxruntime-cpu pybind11 python
```

**Ubuntu / Debian**（官方源没有 ONNX Runtime 的 C++ 包，要手动下）

```bash
sudo apt install -y build-essential cmake libopencv-dev python3-dev python3-venv

# ONNX Runtime C++ (手动下 release 解压)
mkdir -p ~/onnxruntime && cd ~/onnxruntime
# 去 https://github.com/microsoft/onnxruntime/releases 找对应的版本
# 例 (x86_64 CPU, v1.20.1):
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz
tar xzf onnxruntime-linux-x64-1.20.1.tgz --strip-components=1
# 现在 ~/onnxruntime/{include,lib} 就绪

# pybind11 (pip 装也行, 或者 apt)
sudo apt install -y pybind11-dev
#   或: pip install pybind11
```

**Fedora / RHEL**

```bash
sudo dnf install -y gcc-c++ cmake opencv-devel python3-devel pybind11-devel
# ONNX Runtime: 同上, 手动下 release
```

**macOS**（CPU 版可跑，摄像头用 `--source 0`）

```bash
brew install cmake opencv python@3.12
pip install onnxruntime numpy opencv-python pybind11
# ONNX Runtime C++: 下 onnxruntime-osx-x86_64 / arm64 release
```

### 3. 构建（C++ 核心 + Python 扩展）

```bash
cd cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DPython3_EXECUTABLE=$(which python3) \
      -DONNXRUNTIME_ROOT=/usr          # Ubuntu 手动装的话改成 ~/onnxruntime
cmake --build build -j4
```

`ONNXRUNTIME_ROOT` 不传默认找 `/usr`（Arch 的 onnxruntime-cpu 装在那里）。

构建会产出两样东西（一次构建，两种入口）：

| 产物 | 位置 | 用途 |
|------|------|------|
| `rm_armor_detect` | `cpp/build/rm_armor_detect` | C++ CLI 可执行文件 |
| `_armor_native.cpython-3xx-*.so` | 项目根（`cpp/..`） | Python 扩展，`import _armor_native` |

**可选开关**

```bash
cmake -S . -B build -DRM_ARMOR_HIGHGUI=OFF      # 无桌面环境: 不弹窗
cmake -S . -B build -DRM_ARMOR_PYTHON=OFF       # 只要 C++ CLI, 不要 Python 扩展
```

### 4. Linux 上跑一次要装哪些（最短路径）

```bash
# Arch
sudo pacman -S gcc cmake opencv onnxruntime-cpu pybind11 python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
            -DPython3_EXECUTABLE=$(which python3) && cmake --build build -j4
cd .. && python detect.py --source photo.jpg --pnp
```

## 🩺 常见问题

### OpenCV 5 的 `calib3d` 改了名

OpenCV 5 把 calib3d 模块改名成 `opencv_calib`（4.x 叫 `opencv_calib3d`）。
`cpp/CMakeLists.txt` 里已经自动探测两者，**不用改**。如果你在别的项目里遇到：

```
undefined reference to `cv::solvePnP(...)`
```

就把链接改成 `opencv_calib`（5.x）或 `opencv_calib3d`（4.x）。

### `Mat_<double>(3,3) << ...` 编译不过

OpenCV 5 删了 `Mat_` 的逗号初始化算子。本项目的 `pnp_pose.cpp` 已改成
`cv::Mat::eye` + 逐元素赋值，不受影响。自己写的代码里遇到同样问题，
照这个写法改。

### 找不到 onnxruntime

```
fatal error: onnxruntime_cxx_api.h: No such file or directory
```

装 `onnxruntime-cpu`（Arch）或把 ONNXRUNTIME_ROOT 指到解压目录：

```bash
cmake -S . -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### 找不到 Python 扩展（`import _armor_native` 失败）

说明 `_armor_native*.so` 没编出来（或者 Python 版本不对）。
本项目**有回退**：`armor_detector.py` 自动跑纯 Python 实现，结果一致只是慢些。
要拿到 C++ 的加速，检查三件事：

1. 构建时加了 `-DPython3_EXECUTABLE=$(which python3)`（要指向**你实际使用的**那个 python）
2. `pip install pybind11` 或 `sudo apt install pybind11-dev`
3. 装了 `python3-dev`（`Python.h` 的头文件）

### 运行时报 `libjxl.so.0.12` / `libx265.so.224` 之类的错

系统**部分升级**了（pacman 数据库 sync 过但包没升级）。不是本项目的问题：

```bash
sudo pacman -Syu     # 把系统的库和依赖版本对齐
```

### 摄像头打不开

`--source 0` 不行就试 `1`、`2`；Linux 上看有哪些设备：

```bash
ls /dev/video*
v4l2-ctl --list-devices   # 需要 v4l-utils
```

## 🚀 快速开始

### 从零到跑起来（4 步）

**Linux（Arch）**

```bash
git clone https://github.com/patient-Zero-0/rm-armor-detect.git
cd rm-armor-detect

# 1) Python 环境
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) 系统依赖
sudo pacman -S --needed gcc cmake opencv onnxruntime-cpu pybind11 python

# 3) 构建 C++ 核心 + Python 扩展
cd cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
           -DPython3_EXECUTABLE=$(which python3) && cmake --build build -j4 && cd ..

# 4) 跑
python detect.py --source 0            # 摄像头
python detect.py --source test.jpg --pnp --no-show   # 图片 + 3D 位姿
```

**Ubuntu**

```bash
git clone https://github.com/patient-Zero-0/rm-armor-detect.git
cd rm-armor-detect
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

sudo apt install -y build-essential cmake libopencv-dev python3-dev pybind11-dev
# ONNX Runtime C++（手动下，见上面「系统依赖」一节）
mkdir -p ~/onnxruntime && cd ~/onnxruntime
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz
tar xzf onnxruntime-linux-x64-1.20.1.tgz --strip-components=1 && cd -

cd cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
           -DPython3_EXECUTABLE=$(which python3) \
           -DONNXRUNTIME_ROOT=~/onnxruntime && cmake --build build -j4 && cd ..

python detect.py --source test.jpg --pnp --no-show
```

> **只想最快试跑（不编 C++）**：跳过第 3 步，直接 `python detect.py --source test.jpg`
> —— 没有 `_armor_native` 扩展时会自动回退到纯 Python 实现，结果一样，慢一点。

### 摄像头（笔记本内置）

```bash
python detect.py --source 0
```

### 摄像头（外接 USB 摄像头）

```bash
python detect.py --source 1
```

> 打不开时依次试 `--source 0 / 1 / 2`。

### 单张图片

```bash
python detect.py --source photo.jpg
# -> 结果存 out_det.jpg, 终端打印 类别/置信度/bbox
```

### 视频文件

```bash
python detect.py --source clip.mp4 --save out.mp4
```

### 带 3D 位姿（距离 / 偏航 / 俯仰）

```bash
python detect.py --source 0 --pnp           # 摄像头
python detect.py --source photo.jpg --pnp   # 图片
```

输出示例：

```
检测到 2 个装甲板  (111ms)  ->  out_det.jpg
  #0 blue3  conf=0.95  bbox=[485, 388, 589, 494]
       dist=1.59m  yaw=24.5°  pitch=-2.6°  roll=-1.6°
  #1 blue3  conf=0.92  bbox=[711, 438, 897, 522]
       dist=1.03m  yaw=5.7°  pitch=54.5°  roll=-0.6°
```

### 其他常用参数

```bash
python detect.py --source 0 --conf 0.4      # 提高置信度阈值
python detect.py --source 0 --save rec.mp4  # 保存录像
python detect.py --source 0 --no-show       # 不弹窗(机器人/服务器)
python detect.py --source 0 --fx 1344       # 传相机内参 fx
python detect.py --source 0 --fov-factor 1.1  # 无内参时的估算系数
```

| 参数 | 说明 | 默认 |
|------|------|------|
| `--source` | 摄像头索引 / 图片 / 视频 | `0` |
| `--model` | ONNX 模型路径 | `models/best.onnx` |
| `--conf` | 置信度阈值 | `0.25` |
| `--iou` | NMS IoU 阈值 | `0.45` |
| `--pnp` | 启用 PnP 3D 位姿 | 关 |
| `--fx` | 相机内参 fx (像素) | 自动估算 |
| `--fov-factor` | 估算内参: `fx=width*k` | `1.05` |
| `--save` | 输出保存路径 | `out_det.jpg` |
| `--no-show` | 不弹窗 | 关 |

**快捷键：** `q` 或 `ESC` 退出窗口。

## 🧩 作为库使用

```python
import cv2
from armor_detector import ArmorDetector

det = ArmorDetector("models/best.onnx", conf=0.25, pnp=True)

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    results = det.process(frame)          # [{"tid","class","conf","bbox","pose"}]
    for r in results:
        print(r["tid"], r["class"], r["conf"], r["pose"]["dist_m"])
    cv2.imshow("armor", det.draw(frame, results))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
```

`results` 每一项：

```python
{
    "tid": 0,                       # 稳定跟踪 ID
    "class": "blue3",               # 类别名
    "cls_id": 4,                    # 类别索引
    "conf": 0.95,                   # 置信度
    "bbox": [485.0, 388.0, 589.0, 494.0],   # xyxy
    "pose": {                       # --pnp 才有
        "valid": True,
        "dist_m": 1.59,             # 距离(米)
        "yaw": 24.5, "pitch": -2.6, "roll": -1.6,
        "tvec": [x, y, z],          # 相机系 3D 位置(米)
        "rvec": [rx, ry, rz],       # 旋转向量
    },
}
```

## 🗂 类别

| id | 名称 | 含义 |
|----|------|------|
| 0 | red2 | 红方 2 号装甲板 |
| 1 | red1 | 红方 1 号（英雄） |
| 2 | blue2 | 蓝方 2 号 |
| 3 | blue1 | 蓝方 1 号（英雄） |
| 4 | blue3 | 蓝方 3 号 |
| 5 | red3 | 红方 3 号 |

> ⚠️ 类别顺序与训练一致，**改模型要同步改 `CLASS_NAMES`**。

## 📐 PnP 姿态解算说明

`pnp_pose.py` 用 **RM 官方装甲板物理尺寸** 做 `cv2.solvePnP`：

- 小装甲 **AM01**: 140 × 125 mm
- 大装甲 **AM11**: 235 × 127 mm
- 类别→尺寸映射在 `CLASS_ARMOR_SIZE`（1 号为英雄用大装甲，其余小装甲，可自己改）
- 内参：`--fx` 传标定值；没标定就按 `fx = width * fov_factor`（默认 1.05）估算

**有棋盘格可自动标定：**

```python
from pnp_pose import calibrate_camera
K, dist, fx, fy, cx, cy = calibrate_camera(
    chessboard_size=(9, 6), square_size_mm=25.0, img_dir="calib_images")
print(fx, fy, cx, cy)
```

> 距离单位 **米**，角度单位 **度**。`yaw` 是绕相机 Y 轴的偏航，`pitch` 是俯仰。

## ⚡ TensorRT（可选，提速 10 倍）

`models/best.engine` 已在 **Tesla T4** 上导好（TensorRT 11.5.0.63，87.5MB）：

| 方式 | 延迟 | 帧率 |
|------|------|------|
| ONNX Runtime (CPU) | 56.0 ms | 17.9 fps |
| **TensorRT engine (T4)** | **5.18 ms** | **192.9 fps** |

**注意（重要）：**

1. **TensorRT engine 与 GPU 架构强绑定** —— 换卡 (Jetson / 其他代 NVIDIA) 必须重导。
   只需在目标机器上用 `best.onnx` 重新 build 一次即可（约 3 分钟）。
2. TensorRT 11 删了所有精度 flag（`BuilderFlag.FP16` 等）→ 网络变强类型。
   想 FP16 需用 NVIDIA ModelOpt AutoCast 转混合精度 ONNX 再 build。
   不过 193 fps 早就远超 RM 30fps 画面需求，一般不用折腾。
3. 用 TensorRT 时 **不要** 用 pycuda 的 stream 传给 TRT（CUDA context 不同会报 error 400），
   用 `torch.cuda.current_stream().cuda_stream` + `ctx.set_tensor_address(name, tensor.data_ptr())`。

## 🧩 C++ CLI（同一核心，不经 Python）

```bash
# 构建见上, 产物在 cpp/build/rm_armor_detect
./cpp/build/rm_armor_detect --source 0 --model models/best.onnx
./cpp/build/rm_armor_detect --source photo.jpg --model models/best.onnx --pnp
./cpp/build/rm_armor_detect --source clip.mp4 --model models/best.onnx --save out.mp4
```

> 无桌面环境加 `-DRM_ARMOR_HIGHGUI=OFF`（不弹窗，纯检测/存盘）。

## 📦 打包成单文件程序（可选）

不想让别人装 Python？打成**一个可执行文件**，自带模型和所有依赖，拷过去就能跑：

```bash
./build_bin.sh
# 或: PYTHON=/path/to/venv/bin/python ./build_bin.sh

# 产物: dist/rm_armor_detect  (~186MB, 单文件)
./dist/rm_armor_detect --source 0
./dist/rm_armor_detect --source photo.jpg --pnp --no-show
```

> 用 PyInstaller 打包，模型 `models/best.onnx` 和 C++ 扩展 `_armor_native*.so`
> 都已内嵌，运行时解压到临时目录。
> **目标机器只需同架构 Linux（x86_64），不用装 Python / OpenCV / ONNX Runtime。**

## 🧪 本地快速验证

```bash
# 下载/准备一张测试图, 比如现场截图
python detect.py --source test.jpg --pnp --no-show
```

## 📦 依赖速查

```
onnxruntime>=1.16
numpy>=1.24
opencv-python>=4.8
# 可选:
# tensorrt    (读 .engine 时)
# torch       (TRT 推理时用 cuda stream, 或导 engine)
```

C++ 侧：g++ (C++17) + CMake ≥ 3.16 + OpenCV ≥ 4.5 + ONNX Runtime C++ ≥ 1.16
（Python 扩展另需 pybind11 + python3-dev）。各系统安装命令见上面「环境配置」一节。

**已验证：Linux x86_64 (Arch) / Python 3.12 / OpenCV 5.1 / ONNX Runtime 1.32；
TensorRT 11.5 (Tesla T4)。**

## 数据与训练说明

- **数据**: RoboMaster 2025 实拍，3251 训练 / 813 验证，6 类，1920×1080
- **训练**: YOLOv8n, 640, batch 32, 60 epoch, Kaggle Tesla T4
- **数据集出处**: [acceeden/rm-armor-dataset-small](https://www.kaggle.com/datasets/acceeden/rm-armor-dataset-small)（原图 [ethan6666a/robomaster](https://www.kaggle.com/datasets/ethan6666a/robomaster)）
- **训练脚本**: 见 `rm-robot-master` 仓库 (kaggle_kernel / trt_kernel)

## 许可

代码 MIT。模型权重随本项目一起发布（数据集原为 CC0）。
