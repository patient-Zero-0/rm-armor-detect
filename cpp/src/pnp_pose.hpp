// pnp_pose.hpp — RoboMaster 装甲板 PnP 3D 位姿解算
#pragma once

#include <opencv2/core.hpp>

#include <string>

struct PoseResult {
  bool valid = false;
  float dist_m = 0;
  float yaw = 0;    // 度
  float pitch = 0;  // 度
  float roll = 0;   // 度
  cv::Vec3d tvec;   // 米 (相机系)
  cv::Vec3d rvec;
  std::string size_key;
};

class ArmorPnP {
 public:
  ArmorPnP(int width, int height, float fx = 0, float fy = 0, float cx = 0,
           float cy = 0, float fov_factor = 1.05f);

  // bbox: xyxy 像素; cls: 类别索引 (与 CLASS_NAMES 对应)
  PoseResult solve(const cv::Rect2f& bbox, int cls,
                   const std::string& size_override = "") const;

 private:
  cv::Mat K_;
  cv::Mat dist_;
  int width_, height_;
};
