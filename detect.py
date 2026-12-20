#!/usr/bin/env python3
"""
RoboMaster 装甲板识别 —— 统一入口
==================================
用摄像头(内置/外接) 或 图片/视频 来识别装甲板。

用法示例:
    python detect.py --source 0                  # 默认摄像头 (笔记本内置)
    python detect.py --source 1                  # 外接摄像头
    python detect.py --source photo.jpg          # 单张图片
    python detect.py --source clip.mp4           # 视频文件
    python detect.py --source 0 --pnp            # 摄像头 + 3D位姿(距离/角度)
    python detect.py --source photo.jpg --pnp    # 图片 + 3D位姿
    python detect.py --source 0 --save out.mp4   # 保存录像

参数:
    --source    输入源: 摄像头索引(0/1/...) | 图片 | 视频
    --model     模型路径 (默认 models/best.onnx)
    --conf      置信度阈值 (默认 0.25)
    --iou       NMS IoU 阈值 (默认 0.45)
    --pnp       启用 PnP 3D 位姿解算 (输出 距离/偏航/俯仰)
    --fx        相机内参 fx 像素 (不传则按 fov-factor 估算)
    --fov-factor 估算内参用: fx = width * fov_factor (默认 1.05)
    --save      保存输出 (图片 -> 另存 jpg; 视频 -> mp4 路径)
    --no-show   不弹窗, 只保存/打印 (适合无显示器的机器人环境)

按 q 或 ESC 退出摄像头/视频窗口。
"""
import argparse
import os
import sys
import time

import cv2

from armor_detector import ArmorDetector

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _destroy_windows():
    """headless 版 OpenCV 没有 GUI, destroyAllWindows 会抛错, 忽略它"""
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass


def _res_dir():
    """资源根目录: 打包后指向 PyInstaller 解压目录, 源码运行时指向脚本目录"""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def main():
    here = _res_dir()
    ap = argparse.ArgumentParser(
        description="RoboMaster 装甲板识别 (摄像头 / 图片 / 视频)")
    ap.add_argument("--source", default="0",
                    help="摄像头索引(0=内置,1=外接) / 图片路径 / 视频路径")
    ap.add_argument("--model", default=os.path.join(here, "models", "best.onnx"),
                    help="ONNX 模型路径")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--pnp", action="store_true", help="启用 PnP 3D 位姿")
    ap.add_argument("--fx", type=float, default=None, help="相机内参 fx (像素)")
    ap.add_argument("--fov-factor", type=float, default=1.05)
    ap.add_argument("--save", default="", help="输出路径 (图片另存 / 视频 mp4)")
    ap.add_argument("--no-show", action="store_true", help="不弹窗")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"模型不存在: {args.model}\n请先确认 models/best.onnx 在位置")

    det = ArmorDetector(args.model, conf=args.conf, iou=args.iou,
                        pnp=args.pnp, fx=args.fx, fov_factor=args.fov_factor)

    # ---------- 单张图片 ----------
    if args.source.lower().endswith(IMAGE_EXT):
        img = cv2.imread(args.source)
        if img is None:
            sys.exit(f"图片读不了: {args.source}")
        t0 = time.time()
        results = det.process(img)
        dt = (time.time() - t0) * 1000
        out_img = det.draw(img, results)

        out_path = args.save or "out_det.jpg"
        cv2.imwrite(out_path, out_img)
        print(f"\n检测到 {len(results)} 个装甲板  ({dt:.0f}ms)  ->  {out_path}")
        for r in results:
            line = (f"  #{r['tid']} {r['class']}  conf={r['conf']:.2f}  "
                    f"bbox={[round(v) for v in r['bbox']]}")
            print(line)
            p = r.get("pose")
            if p and p.get("valid"):
                print(f"       dist={p['dist_m']:.2f}m  yaw={p['yaw']:.1f}° "
                      f"pitch={p['pitch']:.1f}°  roll={p['roll']:.1f}°")
        if not args.no_show:
            cv2.imshow("RM Armor Detect", out_img)
            cv2.waitKey(0)
            _destroy_windows()
        return

    # ---------- 摄像头 / 视频 ----------
    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        sys.exit(f"打不开输入源: {args.source}\n提示: 摄像头索引试试 0 / 1 / 2")

    writer = None
    frames = 0
    fps_t0 = time.time()
    print(f"\n输入: {'摄像头 ' + args.source if is_cam else args.source}")
    print("按 q / ESC 退出\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_cam:
                print("摄像头读到空帧, 重试...")
                time.sleep(0.05)
                continue
            break

        t0 = time.time()
        results = det.process(frame)
        det.draw(frame, results)
        ms = (time.time() - t0) * 1000
        frames += 1

        # 顶部状态条
        fps = frames / max(1e-6, time.time() - fps_t0)
        cv2.putText(frame, f"{fps:.1f} fps | {ms:.0f}ms | dets={len(results)}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save,
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         30, (w, h))
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("RM Armor Detect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

        if is_cam and not args.no_show:
            continue
        # 视频文件: 每 30 帧打印一次
        if frames % 30 == 0:
            print(f"[{frames}帧] {fps:.1f}fps {ms:.0f}ms dets={len(results)}")

    cap.release()
    if writer:
        writer.release()
        print(f"已保存 -> {args.save}")
    _destroy_windows()
    print(f"完成, 共 {frames} 帧")


if __name__ == "__main__":
    main()
