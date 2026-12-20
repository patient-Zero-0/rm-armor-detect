#!/usr/bin/env bash
# 把 rm-armor-detect 打包成单文件可执行程序 (Linux x86_64)
#
# 用法:
#   ./build_bin.sh            # 用当前 python 环境
#   PYTHON=~/kaggle-venv/bin/python ./build_bin.sh
#
# 产物: dist/rm_armor_detect  (约 130MB, 自带模型, 可直接拷到别的 Linux 机器跑)

set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "[1/2] 检查 pyinstaller ..."
"$PY" -c "import PyInstaller" 2>/dev/null || \
  "$PY" -m pip install --quiet pyinstaller

echo "[2/2] 打包中 (约 1 分钟) ..."
"$PY" -m PyInstaller --noconfirm --clean \
  --onefile \
  --name rm_armor_detect \
  --add-data "models/best.onnx:models" \
  --hidden-import cv2 \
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
