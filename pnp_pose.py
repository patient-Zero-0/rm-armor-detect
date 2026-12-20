#!/usr/bin/env python3
"""
RoboMaster 装甲板 PnP 姿态解算 (solvePnP)
=========================================
从 YOLO 检测框 -> 3D 位姿 (距离 / 朝向 yaw / 俯仰 pitch)

原理 (RM 视觉标准做法):
  1. 装甲板有已知物理尺寸 (RM 官方标准):
       - 小装甲 AM01: 140mm x 125mm
       - 大装甲 AM11: 235mm x 127mm
  2. 检测框的 4 个角点 <-> 装甲板的 4 个 3D 角点 一一对应
  3. cv2.solvePnP 解出旋转向量 rvec + 平移向量 tvec
     - tvec = 装甲板中心在相机坐标系下的 3D 位置 (米)
     - rvec -> 旋转矩阵 -> 欧拉角 (yaw 偏航, pitch 俯仰, roll 翻滚)

使用:
  from pnp_pose import ArmorPnP
  pnp = ArmorPnP(width=1280, height=720, fx=..., fy=..., cx=..., cy=...)
  pose = pnp.solve(bbox, cls)
  -> {"dist_m": 2.31, "yaw": -12.3, "pitch": 4.1, "tvec": [...], "rvec": [...]}

相机内参:
  - 若有标定结果: 传 fx/fy/cx/cy (像素)
  - 若没有: 用典型估算 fx = fy = width * fov_factor (RM 副云台相机常见 ~1.0~1.2)
    可通过 calibrate_camera() 用棋盘图标定后获得精确实参
"""
import math

import cv2
import numpy as np

# RM 官方装甲模块尺寸 (mm)
ARMOR_SIZE = {
    "small": (140.0, 125.0),  # AM01 小装甲
    "large": (235.0, 127.0),  # AM11 大装甲
}

# 类别 -> 装甲尺寸归属 (按实测长宽比推测; 可按机器人兵种重设)
# 1号=英雄(大装甲), 3号=哨兵/步兵(小装甲), 其余默认小装甲
CLASS_ARMOR_SIZE = {
    "red1": "large",  "red2": "small", "red3": "small",
    "blue1": "large", "blue2": "small", "blue3": "small",
}

# 类别名的类别顺序 (与训练一致)
CLASS_NAMES = ["red2", "red1", "blue2", "blue1", "blue3", "red3"]


class ArmorPnP:
    def __init__(self, width=1280, height=720, fx=None, fy=None,
                 cx=None, cy=None, fov_factor=1.05):
        """
        width, height: 输入图像分辨率 (像素)
        fx, fy, cx, cy: 相机内参; 若 None 则用 fov_factor 估算
        fov_factor: fx = width * fov_factor (RM 副云台相机经验值 ~1.0)
        """
        self.width = width
        self.height = height
        fx = fx if fx else width * fov_factor
        fy = fy if fy else fx
        cx = cx if cx else width / 2.0
        cy = cy if cy else height / 2.0
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.dist = np.zeros((4, 1), dtype=np.float64)  # 假设已去畸变

    def _armor_points3d(self, size_key):
        """装甲板 4 个角点的 3D 坐标 (板中心为原点, Z=0, x右 y下)"""
        w, h = ARMOR_SIZE[size_key]
        hw, hh = w / 2.0, h / 2.0
        # 顺序: 左上, 右上, 右下, 左下 (与图像角点对应)
        return np.array([
            [-hw, -hh, 0],
            [hw, -hh, 0],
            [hw, hh, 0],
            [-hw, hh, 0],
        ], dtype=np.float64)

    def solve(self, bbox, cls, size_override=None):
        """
        bbox: (x1,y1,x2,y2) 检测框
        cls: int (类别索引) 或 str (类别名)
        size_override: 强制指定 "small"/"large"
        return: dict 含 dist_m, yaw, pitch, roll, tvec, rvec, valid
        """
        name = CLASS_NAMES[cls] if isinstance(cls, int) else str(cls)
        size_key = size_override or CLASS_ARMOR_SIZE.get(name, "small")

        x1, y1, x2, y2 = [float(v) for v in bbox]
        img_pts = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2],
        ], dtype=np.float64)
        obj_pts = self._armor_points3d(size_key)

        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, self.K, self.dist,
            flags=cv2.SOLVEPNP_IPPE,  # 平面四点最优
        )
        if not ok or tvec[2][0] <= 0:
            return {"valid": False, "dist_m": None, "yaw": None, "pitch": None,
                    "roll": None, "tvec": None, "rvec": None,
                    "size_key": size_key}

        R, _ = cv2.Rodrigues(rvec)
        # 装甲板法向 (Z轴) 在相机坐标系下的方向
        z_axis = R[:, 2]
        # yaw: 绕相机Y轴(水平)偏转; pitch: 绕X轴(俯仰)
        yaw = math.degrees(math.atan2(z_axis[0], z_axis[2]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -z_axis[1]))))

        # roll: 板绕自身Z轴的旋转 (由板的x轴在图像平面上的倾角近似)
        x_axis = R[:, 0]
        roll = math.degrees(math.atan2(x_axis[1], x_axis[0]))

        t = tvec.flatten() / 1000.0  # mm -> m
        dist = float(np.linalg.norm(t))

        return {
            "valid": True,
            "dist_m": float(dist),
            "yaw": float(yaw),
            "pitch": float(pitch),
            "roll": float(roll),
            "tvec": [float(v) for v in t],
            "rvec": [float(v) for v in rvec.flatten()],
            "size_key": size_key,
        }


# ----------------------------------------------------------------------
# 相机标定 (棋盘格) — 有标定需求时调用
# ----------------------------------------------------------------------
def calibrate_camera(chessboard_size=(9, 6), square_size_mm=25.0,
                    img_dir="calib_images", pattern="*.jpg"):
    """
    用棋盘格图片标定相机内参。
    chessboard_size: 内角点个数 (列, 行)
    square_size_mm: 每个方格物理边长 (mm)
    返回 (K, dist, fx, fy, cx, cy)
    """
    import glob
    files = sorted(glob.glob(f"{img_dir}/{pattern}"))
    if not files:
        raise FileNotFoundError(f"no calib images in {img_dir}")

    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size_mm

    obj_points, img_points = [], []
    gray_shape = None
    for f in files:
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_shape = gray.shape
        ok, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
        if not ok:
            continue
        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        img_points.append(corners2)
        obj_points.append(objp)

    if not img_points:
        raise RuntimeError("棋盘格角点没找到, 检查图片/尺寸")

    ret, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, gray_shape[::-1], None, None)
    print(f"标定完成: rms={ret:.3f}  fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
    return K, dist, K[0, 0], K[1, 1], K[0, 2], K[1, 2]
