#!/usr/bin/env python3
"""
RoboMaster 装甲板检测核心
=========================
YOLOv8n(ONNX) 推理 + 多帧 IoU 跟踪 + 可选 PnP 3D 位姿。

这个模块只依赖 onnxruntime + numpy + opencv,
不依赖 ultralytics / torch —— 适合部署到机器人板载 (NUC / Jetson / 树莓派)。

主要类:
    ArmorDetector  —— 检测 + 跟踪 + PnP 的整合入口
"""
import time
from collections import deque

import cv2
import numpy as np

# 与训练一致的类别顺序 (classes.txt)
CLASS_NAMES = ["red2", "red1", "blue2", "blue1", "blue3", "red3"]

# 画框颜色 (BGR)
CLASS_COLORS = {
    0: (0, 0, 255),    # red2 红
    1: (0, 0, 200),    # red1 深红
    2: (255, 0, 0),    # blue2 蓝
    3: (200, 0, 0),    # blue1 深蓝
    4: (255, 128, 0),  # blue3 亮蓝
    5: (0, 0, 128),    # red3 暗红
}


def nms(boxes, scores, iou_thresh):
    """经典 NMS。boxes: [N,4] xyxy"""
    if len(boxes) == 0:
        return []
    idxs = cv2.dnn.NMSBoxes(
        [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
         for b in boxes],
        scores.tolist(), 0.0, iou_thresh,
    )
    return np.array(idxs).flatten().tolist() if len(idxs) else []


class SimpleTracker:
    """基于 IoU 的贪心匹配跟踪器 + 轨迹平滑。

    应对装甲板被遮挡/灯条闪烁导致的单帧跳变:
    给每个目标分配稳定 track_id, 并保留最近 N 帧的 bbox 用于中值平滑。
    """

    def __init__(self, iou_thresh=0.3, max_lost=15, smooth_len=5):
        self.tracks = {}   # tid -> dict
        self.next_id = 0
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.smooth_len = smooth_len

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, dets):
        """dets: list of (bbox_xyxy, cls, score) -> list of (tid, bbox, cls, score)"""
        unmatched = set(self.tracks.keys())
        used_det = set()
        matched = []

        # 贪心: 每个检测找 IoU 最高且未匹配的同类别轨迹
        for di, (bbox, cls, score) in enumerate(dets):
            best_tid, best_iou = None, self.iou_thresh
            for tid in unmatched:
                if self.tracks[tid]["cls"] != cls:
                    continue
                iv = self._iou(self.tracks[tid]["bbox"], bbox)
                if iv > best_iou:
                    best_iou, best_tid = iv, tid
            if best_tid is not None:
                unmatched.discard(best_tid)
                used_det.add(di)
                matched.append((best_tid, bbox, cls, score))

        # 没匹配上的检测 -> 新轨迹
        for di, (bbox, cls, score) in enumerate(dets):
            if di in used_det:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "bbox": bbox, "cls": cls, "score": score,
                "lost": 0, "hist": deque(maxlen=self.smooth_len),
            }
            self.tracks[tid]["hist"].append(bbox)
            matched.append((tid, bbox, cls, score))

        # 更新匹配轨迹, 未匹配的 lost++
        out = []
        for tid, bbox, cls, score in matched:
            tr = self.tracks[tid]
            tr["bbox"] = bbox
            tr["score"] = score
            tr["lost"] = 0
            tr["hist"].append(bbox)
            out.append((tid, bbox, cls, score))

        for tid in unmatched:
            self.tracks[tid]["lost"] += 1
        for tid in [t for t, v in self.tracks.items() if v["lost"] > self.max_lost]:
            del self.tracks[tid]
        return out

    def smooth_bbox(self, tid):
        """最近 N 帧 bbox 的中值 — 抗单帧抖动"""
        hist = np.array(self.tracks[tid]["hist"])
        return tuple(np.median(hist, axis=0).tolist())


class YoloOnnx:
    """YOLOv8n ONNX 推理 (onnxruntime, CPU)。"""

    def __init__(self, onnx_path, imgsz=640, conf=0.25, iou=0.45):
        import onnxruntime as ort
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        avail = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.using = self.session.get_providers()[0]
        print(f"[YoloOnnx] {onnx_path}  input={self.input_name}  provider={self.using}")

    def _preprocess(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.imgsz / h0, self.imgsz / w0)
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        top = (self.imgsz - nh) // 2
        left = (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), r, left, top

    def _postprocess(self, out, r, left, top, img_shape):
        pred = out[0]  # -> (4+nc, N) 或 (N, 4+nc)
        if pred.shape[0] < pred.shape[1] and pred.shape[0] < 100:
            pred = pred.T
        boxes = pred[:, :4]
        scores = pred[:, 4:]
        conf = scores.max(axis=1)
        cls = scores.argmax(axis=1)
        mask = conf > self.conf
        if not mask.any():
            return []
        boxes, conf, cls = boxes[mask], conf[mask], cls[mask]

        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = ((cx - w / 2) - left) / r
        y1 = ((cy - h / 2) - top) / r
        x2 = ((cx + w / 2) - left) / r
        y2 = ((cy + h / 2) - top) / r
        ih, iw = img_shape[:2]
        xyxy = np.stack([x1.clip(0, iw), y1.clip(0, ih),
                         x2.clip(0, iw), y2.clip(0, ih)], axis=1).astype(np.float32)

        keep = nms(xyxy, conf, self.iou)
        return [(tuple(xyxy[k].tolist()), int(cls[k]), float(conf[k])) for k in keep]

    def detect(self, img):
        """返回 [(bbox_xyxy, cls, conf), ...]"""
        blob, r, left, top = self._preprocess(img)
        out = self.session.run(None, {self.input_name: blob})[0]
        return self._postprocess(out, r, left, top, img.shape)


class ArmorDetector:
    """RM 装甲板检测器 — 检测 + 跟踪 + 可选 PnP 的整合入口。

    用法:
        det = ArmorDetector("models/best.onnx", pnp=True)
        results = det.process(frame)
        # results = [{"tid":..,"class":..,"conf":..,"bbox":..,"pose":{...}}, ...]
        frame = det.draw(frame, results)
    """

    def __init__(self, onnx_path, conf=0.25, iou=0.45, pnp=False,
                 fx=None, fov_factor=1.05):
        self.model = YoloOnnx(onnx_path, conf=conf, iou=iou)
        self.tracker = SimpleTracker()
        self.pnp_enabled = pnp
        self._pnp = None
        self._fx = fx
        self._fov_factor = fov_factor

    def _pnp_for(self, w, h):
        if self._pnp is None or (self._pnp.width, self._pnp.height) != (w, h):
            from pnp_pose import ArmorPnP
            self._pnp = ArmorPnP(width=w, height=h, fx=self._fx,
                                 fov_factor=self._fov_factor)
        return self._pnp

    def process(self, frame):
        """一帧 -> 结果列表"""
        dets = self.model.detect(frame)
        tracked = self.tracker.update(dets)

        pnp_obj = None
        if self.pnp_enabled:
            h, w = frame.shape[:2]
            pnp_obj = self._pnp_for(w, h)

        results = []
        for tid, bbox, cls, score in tracked:
            item = {
                "tid": tid, "class": CLASS_NAMES[cls], "cls_id": cls,
                "conf": score, "bbox": [float(v) for v in bbox],
            }
            if pnp_obj is not None:
                item["pose"] = pnp_obj.solve(bbox, cls)
            results.append(item)
        return results

    def draw(self, frame, results):
        """在画面上画框 / 标签 / 位姿"""
        for r in results:
            x1, y1, x2, y2 = [int(v) for v in r["bbox"]]
            cls = r["cls_id"]
            color = CLASS_COLORS.get(cls, (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # 平滑框 (细黄线)
            if r["tid"] in self.tracker.tracks:
                sb = self.tracker.smooth_bbox(r["tid"])
                sx1, sy1, sx2, sy2 = [int(v) for v in sb]
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 255), 1)

            label = f"#{r['tid']} {r['class']} {r['conf']:.2f}"
            cv2.putText(frame, label, (x1, max(14, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            pose = r.get("pose")
            if pose and pose.get("valid"):
                pl = f"{pose['dist_m']:.1f}m y{pose['yaw']:.0f} p{pose['pitch']:.0f}"
                cv2.putText(frame, pl, (x1, min(frame.shape[0] - 6, y2 + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return frame
