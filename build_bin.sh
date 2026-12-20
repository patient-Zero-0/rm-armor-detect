#!/usr/bin/env bash
# 把 rm-armor-detect 打包成单文件可执行程序 (Linux x86_64)
#
# 前置: 先编译 C++ 核心 + Python 扩展 (见 README 的"一键构建")
#       cpp/build/rm_armor_detect 和 _armor_native*.so 必须存在
#
# 用法:
#   ./build_bin.sh            # 用当前 python 环境
#   PYTHON=~/kaggle-venv/bin/python ./build_bin.sh
#
# 产物: dist/rm_armor_detect  (约 130MB, 自带模型, 可直接拷到别的 Linux 机器跑)

set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "[1/3] 检查 pyinstaller ..."
"$PY" -c "import PyInstaller" 2>/dev/null || \
  "$PY" -m pip install --quiet pyinstaller

echo "[2/3] 检查 C++ 扩展 ..."
if ! ls _armor_native*.so >/dev/null 2>&1; then
  echo "!! 未找到 _armor_native 扩展。请先构建 C++ 核心:"
  echo "   cd cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \\"
  echo "     -DPython3_EXECUTABLE=$PY && cmake --build build -j4"
  exit 1
fi
ls -lh _armor_native*.so

echo "[3/3] 打包中 (约 1 分钟) ..."
SO=$(ls _armor_native*.so | head -1)
"$PY" -m PyInstaller --noconfirm --clean \
  --onefile \
  --name rm_armor_detect \
  --add-data "models/best.onnx:models" \
  --add-binary "$SO:." \
  --hidden-import cv2 \
  --hidden-import _armor_native \
  --collect-all onnxruntime \
  --collect-all cv2 \
  detect.py

echo
echo "完成 -> dist/rm_armor_detect"
ls -lh dist/rm_armor_detect
echo
echo "用法 (可直接拷走, 不需要 python):"
echo "  ./dist/rm_armor_detect --source 0"
echo "  ./dist/rm_armor_detect --source photo.jpg --pnp"
