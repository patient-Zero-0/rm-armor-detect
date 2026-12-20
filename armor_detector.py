#!/usr/bin/env python3
"""
RoboMaster 装甲板检测 —— Python 层
====================================
这个模块是**薄封装**: 核心 (ONNX 推理 / 跟踪 / PnP) 走 C++17 扩展
`_armor_native` (见 cpp/src/, pybind11 绑定)。

若 C++ 扩展没编译出来, 自动回退到纯 Python 实现 (结果完全一致,
但慢一些) —— 两条路的本体逻辑是同一套, 由 cpp/ 和本文件共用。

用法:
    from armor_detector import ArmorDetector
    det = ArmorDetector("models/best.onnx", pnp=True)
    results = det.process(frame)      # list[dict]
    frame   = det.draw(frame, results)
"""
import os
import sys

import cv2
import numpy as np

# 类别表 (与训练一致)
CLASS_NAMES = ["red2", "red1", "blue2", "blue1", "blue3", "red3"]
CLASS_COLORS = {
    0: (0, 0, 255), 1: (0, 0, 200),
    2: (255, 0, 0), 3: (200, 0, 0),
    4: (255, 128, 0), 5: (0, 0, 128),
}

# 尝试加载 C++ 扩展
try:
    import _armor_native as _native
    HAS_NATIVE = True
except ImportError:
    _native = None
    HAS_NATIVE = False


# ======================================================================
# 纯 Python 回退实现 (只在 C++ 扩展缺失时用)
# ======================================================================
def _python_fallback_note():
    print("[armor_detector] 未找到 C++ 扩展 _armor_native, 回退到纯 Python 实现",
          file=sys.stderr)


class SimpleTracker:
    """IoU 贪心匹配跟踪器 + 中值平滑 (纯 Python 回退用)"""

    def __init__(self, iou_thresh=0.3, max_lost=15, smooth_len=5):
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.smooth_len = smooth_len
        self.tracks = {}   # tid -> {"bbox":…, "cls":…, "lost":0, "hist":[...] }
        self.next_id = 0

    @staticmethod
    def _iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        ua = ((a[2] - a[0]) * (a[3] - a[1])
              + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        return inter / ua if ua > 0 else 0.0

    def update(self, dets):
        """dets: [(bbox, cls, score), ...] -> [(tid, bbox, cls, score), ...]"""
        unmatched = set(self.tracks.keys())
        used = [False] * len(dets)
        out = []

        for i, (bbox, cls, score) in enumerate(dets):
            best_tid, best_iou = -1, self.iou_thresh
            for tid in unmatched:
                tr = self.tracks[tid]
                if tr["cls"] != cls:
                    continue
                v = self._iou(tr["bbox"], bbox)
                if v > best_iou:
                    best_iou, best_tid = v, tid
            if best_tid >= 0:
                unmatched.discard(best_tid)
                used[i] = True
                out.append((best_tid, bbox, cls, score))

        for i, (bbox, cls, score) in enumerate(dets):
            if used[i]:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"bbox": bbox, "cls": cls, "lost": 0,
                                "hist": [bbox]}
            out.append((tid, bbox, cls, score))

        for tid, bbox, cls, score in out:
            tr = self.tracks[tid]
            tr["bbox"] = bbox
            tr["lost"] = 0
            tr["hist"].append(bbox)
            if len(tr["hist"]) > self.smooth_len:
                tr["hist"].pop(0)

        for tid in unmatched:
            self.tracks[tid]["lost"] += 1

        dead = [t for t, tr in self.tracks.items() if tr["lost"] > self.max_lost]
        for t in dead:
            del self.tracks[t]
        return out

    def smooth_bbox(self, tid):
        h = self.tracks[tid]["hist"]
        if not h:
            return self.tracks[tid]["bbox"]
        arr = np.array(h)
        return list(np.median(arr, axis=0))


class ArmorDetector:
    """RM 装甲板检测器 —— 检测 + 跟踪 + 可选 PnP 的整合入口。

    默认使用 C++17 扩展 (_armor_native)；若它没编译出来，回退到纯 Python。

    用法:
        det = ArmorDetector("models/best.onnx", pnp=True)
        results = det.process(frame)
        # results = [{"tid":..,"class":..,"conf":..,"bbox":..,"pose":{...}}, ...]
        frame = det.draw(frame, results)
    """

    def __init__(self, onnx_path, conf=0.25, iou=0.45, pnp=False,
                 fx=None, fov_factor=1.05):
        self.cpp = None
        if HAS_NATIVE:
            self.cpp = _native.ArmorDetector(
                onnx_path, float(conf), float(iou), bool(pnp),
                float(fx) if fx else 0.0, float(fov_factor))
        else:
            _python_fallback_note()
            self._init_python(onnx_path, conf, iou, pnp, fx, fov_factor)

    # ---------- 纯 Python 初始化 (回退路径) ----------
    def _init_python(self, onnx_path, conf, iou, pnp, fx, fov_factor):
        import onnxruntime as ort
        self._sess = ort.InferenceSession(onnx_path,
                                          providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name
        self._imgsz = 640
        self._conf = conf
        self._iou = iou
        self.tracker = SimpleTracker()
        self.pnp_enabled = pnp
        self._pnp = None
        self._fx = fx
        self._fov_factor = fov_factor

    def _preprocess(self, img):
        h0, w0 = img.shape[:2]
        s = min(self._imgsz / h0, self._imgsz / w0)
        nh, nw = int(round(h0 * s)), int(round(w0 * s))
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((self._imgsz, self._imgsz, 3), 114, dtype=np.uint8)
        top, left = (self._imgsz - nh) // 2, (self._imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None, ...]
        return blob, s, left, top

    def _postprocess(self, out, r, left, top, img_shape):
        if out.ndim == 3:
            out = out[0]
        # [4+nc, N] 或 [N, 4+nc]
        transposed = out.shape[0] < out.shape[1] and out.shape[0] < 100
        if transposed:
            data = out.T          # -> [N, 4+nc]
        else:
            data = out
        boxes = data[:, :4]
        scores = data[:, 4:]
        cls_ids = scores.argmax(1)
        confs = scores[np.arange(len(scores)), cls_ids]

        keep = confs > self._conf
        boxes, confs, cls_ids = boxes[keep], confs[keep], cls_ids[keep]
        if len(boxes) == 0:
            return []

        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - w / 2 - left) / r
        y1 = (cy - h / 2 - top) / r
        x2 = (cx + w / 2 - left) / r
        y2 = (cy + h / 2 - top) / r
        H, W = img_shape[:2]
        x1 = np.clip(x1, 0, W); y1 = np.clip(y1, 0, H)
        x2 = np.clip(x2, 0, W); y2 = np.clip(y2, 0, H)

        # NMS
        order = confs.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (x2[i] - x1[i]) * (y2[i] - y1[i])
            area_o = (x2[order[1:]] - x1[order[1:]]) * (y2[order[1:]] - y1[order[1:]])
            iou = inter / (area_i + area_o - inter + 1e-6)
            order = order[1:][iou < self._iou]
        return [(list(map(float, [x1[i], y1[i], x2[i], y2[i]])),
                 int(cls_ids[i]), float(confs[i])) for i in keep]

    def _python_process(self, frame):
        blob, r, left, top = self._preprocess(frame)
        out = self._sess.run(None, {self._input_name: blob})[0]
        dets = self._postprocess(out, r, left, top, frame.shape)
        tracked = self.tracker.update(dets)

        pnp_obj = None
        if self.pnp_enabled:
            h, w = frame.shape[:2]
            if self._pnp is None or (self._pnp.width, self._pnp.height) != (w, h):
                from pnp_pose import ArmorPnP
                self._pnp = ArmorPnP(width=w, height=h, fx=self._fx,
                                     fov_factor=self._fov_factor)
            pnp_obj = self._pnp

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

    # ---------- 对外接口 ----------
    def process(self, frame):
        """一帧 -> 结果列表 list[dict]"""
        if self.cpp is not None:
            out = self.cpp.process(frame)
            # C++ 返回 cls (int) -> 统一成 cls_id, bbox tuple -> list
            for r in out:
                r["cls_id"] = r.pop("cls")
                r["bbox"] = list(r["bbox"])
            return out
        return self._python_process(frame)

    def draw(self, frame, results):
        """在画面上画框 / 标签 / 位姿"""
        if self.cpp is not None:
            # C++ draw 需要 dict 里带 cls (int); 我们已把它改成 cls_id
            conv = []
            for r in results:
                d = dict(r)
                d["cls"] = d.pop("cls_id")
                d["bbox"] = tuple(d["bbox"])
                conv.append(d)
            return self.cpp.draw(frame, conv)

        for r in results:
            x1, y1, x2, y2 = [int(v) for v in r["bbox"]]
            cls = r["cls_id"]
            color = CLASS_COLORS.get(cls, (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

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
